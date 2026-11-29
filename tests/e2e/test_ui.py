"""Browser end-to-end tests of the web UI (src/visaguide/api/static/index.html).

Real Chromium against the real FastAPI app; only the RAG pipeline, rate limiter
and budget are scripted fakes (see conftest.py). No sleeps: every wait is a
Playwright auto-waiting assertion or an explicit gate the test releases.

Run:  pytest -m e2e            (add --headed to watch, --tracing retain-on-failure
                                to keep a trace of each failing test)
"""

import json
import re
import time

import pytest
from playwright.sync_api import Page, expect

from visaguide.generation.answer import AnswerResult, Citation
from visaguide.generation.llm import Usage

pytestmark = pytest.mark.e2e

QUESTION = "How much money do I need in my blocked account?"
ANSWER = ("You need **€11,904** per year in a blocked account [S1][S2].\n"
          "- Open the account before you apply [S1]\n"
          "- Bring the confirmation to your appointment [S3]\n"
          "\n"
          "Some offices accept other proof [S9].")
CITATIONS = [
    Citation("S1", "d1#s0001", "https://www.auswaertiges-amt.de/visa", "Student visa",
             "11,904 euros per year", True),
    Citation("S1", "d1#s0001", "https://www.auswaertiges-amt.de/visa", "Student visa",
             "11,904 euros per year", True),                 # exact duplicate: shown once
    Citation("S1", "d1#s0002", "https://www.auswaertiges-amt.de/visa", "Student visa",
             "open it before you apply", False),             # same id, second (unverified) quote
    Citation("S2", "d2#s0003", "https://www.daad.de/en/financing", "DAAD: Financing",
             "a blocked account", True),
    Citation("S3", "d2#s0004", "https://www.daad.de/en/appointment", "DAAD: Appointment",
             "words the source never said", False),
    Citation("S9", "", "", "", "invented", False),           # unknown id: server drops it
]
DRAFT_PIECES = ["You need **€11,904** ", "per year [S1]", "[S2]. Open the account"]


def result(question, answer=ANSWER, citations=CITATIONS, coverage="full"):
    return AnswerResult(
        question=question, answer=answer, refused=coverage == "none", citations=citations,
        retrieved=[], model="fake", stop_reason="end_turn",
        usage=Usage(input_tokens=0, output_tokens=0), cost_usd=0.0, coverage=coverage)


# ---- scenarios: what the fake pipeline does for one request ----

def answers(answer=ANSWER, citations=CITATIONS, coverage="full", pieces=DRAFT_PIECES):
    def script(question, on_text, pipe):
        for p in pieces if on_text else []:
            on_text(p)
            time.sleep(0.02)   # server-side pacing so deltas arrive as separate events
        return result(question, answer, citations, coverage)
    return script


def holds(pieces=DRAFT_PIECES):
    """Streams the draft, then blocks until the test sets pipe.gate."""
    def script(question, on_text, pipe):
        gate = pipe.gate
        for p in pieces:
            on_text(p)
        gate.wait(30)
        return result(question)
    return script


def fails(question, on_text, pipe):
    raise TimeoutError("upstream timed out")


# ---- helpers ----

def ask(page: Page, question=QUESTION):
    page.get_by_label("Your question").fill(question)
    page.get_by_role("button", name="Ask", exact=True).click()


def result_box(page: Page):
    return page.locator("#out .result")


def expect_answer_rendered(page: Page, question=QUESTION):
    expect(result_box(page).get_by_role("heading", level=2)).to_have_text(question)
    expect(page.locator("#out .badge")).to_be_visible()
    expect(page.get_by_role("button", name="Ask", exact=True)).to_be_enabled()


# ---- asking ----

def test_ask_button_streams_draft_then_renders_checked_answer(app, server):
    server.pipeline.use(holds())
    expect(page_suggestions(app)).to_be_visible()
    ask(app)

    draft = app.locator("#out .draft")
    expect(draft).to_have_text("You need €11,904 per year. Open the account")   # no ** or [S#]
    expect(draft).not_to_contain_text("[S")                     # markers hidden while drafting
    expect(app.locator("#stage-text")).to_contain_text("Writing the answer")
    expect(app.get_by_role("button", name="Stop")).to_be_visible()
    expect(page_suggestions(app)).to_be_hidden()                # hidden while asking

    server.pipeline.gate.set()
    expect_answer_rendered(app)
    expect(draft).to_have_count(0)                              # checked answer replaced it
    expect(app.locator("#out")).not_to_have_attribute("aria-busy", "true")
    expect(page_suggestions(app)).to_be_hidden()                # and stay hidden afterwards
    assert server.pipeline.questions == [QUESTION]


def page_suggestions(page: Page):
    return page.get_by_role("region", name="Example questions")


def test_enter_asks_and_shift_enter_inserts_newline(app, server):
    server.pipeline.use(answers())
    box = app.get_by_label("Your question")
    box.click()
    box.press_sequentially("How much money")
    box.press("Shift+Enter")
    box.press_sequentially("do I need?")
    expect(box).to_have_value("How much money\ndo I need?")
    expect(app.locator("#out")).to_be_hidden()                  # Shift+Enter did not ask
    assert server.pipeline.questions == []

    box.press("Enter")
    expect_answer_rendered(app, "How much money do I need?")    # newline normalised to a space
    assert server.pipeline.questions == ["How much money do I need?"]


def test_short_question_is_not_sent(app, server):
    server.pipeline.use(answers())
    ask(app, "hi")
    expect(app.get_by_label("Your question")).to_be_focused()
    expect(app.locator("#out")).to_be_hidden()
    assert server.pipeline.questions == []


def test_clicking_an_example_question_asks_it(app, server):
    server.pipeline.use(answers())
    example = page_suggestions(app).get_by_role("button").nth(3)
    text = example.inner_text().strip()
    example.click()
    expect_answer_rendered(app, text)
    expect(app.get_by_label("Your question")).to_have_value(text)
    expect(page_suggestions(app)).to_be_hidden()
    assert server.pipeline.questions == [text]


# ---- the checked answer ----

def test_final_answer_rendering(app, server):
    server.pipeline.use(answers())
    ask(app)
    expect_answer_rendered(app)
    out = result_box(app)

    expect(out.locator(".badge")).to_have_text("Answered from the sources")
    expect(out.locator(".badge")).to_have_class(re.compile(r"\bfull\b"))

    answer = out.locator(".answer")
    expect(answer.locator("strong")).to_have_text("€11,904")    # **bold**
    expect(answer.locator("ul > li")).to_have_text([
        "Open the account before you apply S1",
        "Bring the confirmation to your appointment S3"])       # "- " lines become a list
    expect(answer).not_to_contain_text("**")
    expect(answer).not_to_contain_text("[S")                    # no raw markers, [S9] dropped
    cites = answer.locator("a.cite")
    expect(cites).to_have_text(["S1", "S2", "S1", "S3"])
    expect(answer.get_by_role("link", name="Source S9")).to_have_count(0)
    expect(answer).to_contain_text("accept other proof.")   # no stray space where [S9] was

    sources = out.get_by_role("region", name="Sources")
    expect(sources.get_by_role("heading")).to_have_text("3 sources")
    items = sources.locator("ol > li")
    expect(items).to_have_count(3)                              # S1 x3 grouped into one, S9 gone
    expect(items.locator(".src-id")).to_have_text(["S1", "S2", "S3"])
    s1 = app.locator("#src-S1")
    expect(s1.get_by_role("link", name="Student visa")).to_have_attribute(
        "href", "https://www.auswaertiges-amt.de/visa")
    expect(s1.locator(".src-meta")).to_have_text("auswaertiges-amt.de · retrieved 2026-11-18")
    expect(s1.locator("blockquote q")).to_have_text(["11,904 euros per year",
                                                     "open it before you apply"])
    expect(s1.locator(".check")).to_have_text(["Quote found in the source",
                                               "Quote not found word-for-word in the source"])
    expect(s1.locator(".check.ok")).to_have_count(1)
    expect(s1.locator(".check.no")).to_have_count(1)
    expect(app.locator("#src-S3 .check.no")).to_have_count(1)
    expect(app.locator("#src-S2 .src-meta")).to_have_text("daad.de · retrieved 2026-11-20")
    expect(app.locator("#src-S9")).to_have_count(0)

    # [S#] links jump to their source
    answer.get_by_role("link", name="Source S2").click()
    expect(app).to_have_url(re.compile(r"#src-S2$"))
    expect(app.locator("#src-S2")).to_be_in_viewport()
    assert app.evaluate("document.querySelector(':target')?.id") == "src-S2"

    expect(out.locator(".disclaimer")).to_contain_text("not legal advice")


def test_follow_up_clears_the_box_and_asks_again(app, server):
    server.pipeline.use(answers())
    ask(app)
    expect_answer_rendered(app)
    app.get_by_role("button", name="Ask a follow-up").click()
    box = app.get_by_label("Your question")
    expect(box).to_have_value("")
    expect(box).to_be_focused()
    ask(app, "And how long is it valid?")
    expect_answer_rendered(app, "And how long is it valid?")
    expect(app.locator("#out .result")).to_have_count(1)
    assert server.pipeline.questions == [QUESTION, "And how long is it valid?"]


@pytest.mark.parametrize("coverage, badge, shows_next", [
    ("partial", "Partly answered: some information is missing", False),
    ("none", "Not found in the sources", True),
])
def test_coverage_badges(app, server, coverage, badge, shows_next):
    cites = CITATIONS[3:4] if coverage == "partial" else []
    text = ("The sources cover the amount [S2]." if coverage == "partial"
            else "The sources don't say.")
    server.pipeline.use(answers(text, cites, coverage))
    ask(app)
    expect_answer_rendered(app)
    expect(app.locator("#out .badge")).to_have_text(badge)
    expect(app.locator("#out .badge")).to_have_class(re.compile(rf"\b{coverage}\b"))
    expect(app.locator("#out .next")).to_have_count(1 if shows_next else 0)
    expect(app.get_by_role("region", name="Sources")).to_have_count(0 if coverage == "none" else 1)


# ---- stopping ----

@pytest.mark.parametrize("how", ["button", "escape"])
def test_stop_aborts_and_shows_stopped_message(app, server, how):
    server.pipeline.use(holds())
    ask(app)
    expect(app.locator("#out .draft")).to_be_visible()
    if how == "button":
        app.get_by_role("button", name="Stop").click()
    else:
        app.keyboard.press("Escape")
    expect(app.get_by_role("alert")).to_contain_text("Stopped. The answer wasn't finished.")
    expect(app.get_by_role("button", name="Ask", exact=True)).to_be_visible()   # back to idle
    expect(app.locator("#out .draft")).to_have_count(0)

    server.pipeline.gate.set()                                  # the abandoned answer finishes
    server.pipeline.reset()
    server.pipeline.use(answers())
    app.get_by_role("button", name="Try again").click()         # and the UI can ask again
    expect_answer_rendered(app)


# ---- refusals and failures ----

def test_rate_limited_shows_wait_time_and_try_again_works(app, server):
    server.limiter.refusals.append(42)
    server.pipeline.use(answers())
    ask(app)
    alert = app.get_by_role("alert")
    expect(alert).to_contain_text("Too many questions from you right now.")
    expect(alert).to_contain_text("You can ask again in 42 seconds.")
    assert server.pipeline.questions == []                      # refused before the pipeline

    alert.get_by_role("button", name="Try again").click()
    expect_answer_rendered(app)
    expect(app.get_by_role("alert")).to_have_count(0)
    assert server.pipeline.questions == [QUESTION]


def test_rate_limited_one_second_is_singular(app, server):
    server.limiter.refusals.append(1)
    ask(app)
    expect(app.get_by_role("alert")).to_contain_text("You can ask again in 1 second.")


def test_budget_exhausted_message(app, server):
    server.budget.exhausted = True
    ask(app)
    expect(app.get_by_role("alert")).to_contain_text("reached today's usage budget")


def test_validation_error_message(app, server):
    # Python's str.split() treats \x1f as whitespace, JavaScript's \s does not: the
    # browser sends 4 characters, the server normalises them to "ab" and answers 422.
    server.pipeline.use(answers())
    ask(app, "ab\x1f\x1f")
    expect(app.get_by_role("alert")).to_contain_text(
        "Please enter a question between 3 and 500 characters.")
    assert server.pipeline.questions == []


def test_stream_error_event_shows_message(app, server):
    server.pipeline.use(fails)
    ask(app)
    expect(app.get_by_role("alert")).to_contain_text(
        "The answer service is temporarily unavailable.")
    expect(app.get_by_role("button", name="Ask", exact=True)).to_be_visible()


def test_stream_closed_before_done(app, server):
    app.route("**/ask/stream", lambda route: route.fulfill(
        status=200, content_type="text/event-stream",
        body='event: delta\ndata: {"text": "You need"}\n\n'))
    ask(app)
    expect(app.get_by_role("alert")).to_contain_text(
        "The connection closed before the answer was complete.")


def test_network_failure_shows_friendly_message(app, server):
    app.route("**/ask/stream", lambda route: route.abort("internetdisconnected"))
    ask(app)
    expect(app.get_by_role("alert")).to_contain_text("Network error", timeout=3000)


def test_network_failure_shows_an_error_and_recovers(app, server):
    app.route("**/ask/stream", lambda route: route.abort("internetdisconnected"))
    ask(app)
    expect(app.get_by_role("alert")).to_be_visible()
    expect(app.get_by_role("button", name="Ask", exact=True)).to_be_visible()
    app.unroute("**/ask/stream")
    server.pipeline.use(answers())
    app.get_by_role("button", name="Try again").click()
    expect_answer_rendered(app)


# ---- copy, counter ----

def test_copy_answer_puts_answer_and_sources_on_clipboard(app, server):
    server.pipeline.use(answers())
    ask(app)
    expect_answer_rendered(app)
    copy = app.locator("#out .actions button").first
    expect(copy).to_have_text("Copy answer")
    copy.click()
    expect(copy).to_have_text("Copied")
    # The OS clipboard turns newlines into CRLF on Windows; compare text, not line endings.
    copied = app.evaluate("navigator.clipboard.readText()").replace("\r\n", "\n")
    assert copied == ANSWER + (
        "\n\nSources:\n"
        "[S1] Student visa - https://www.auswaertiges-amt.de/visa (retrieved 2026-11-18)\n"
        "[S2] DAAD: Financing - https://www.daad.de/en/financing (retrieved 2026-11-20)\n"
        "[S3] DAAD: Appointment - https://www.daad.de/en/appointment (retrieved 2026-11-20)")


def test_character_counter_appears_only_near_the_limit(app, server):
    box, count = app.get_by_label("Your question"), app.locator("#count")
    box.fill("x" * 399)
    expect(count).to_be_hidden()
    box.fill("x" * 400)
    expect(count).to_be_visible()
    expect(count).to_have_text("· 400/500")
    expect(count).not_to_have_class(re.compile(r"\bnear\b"))
    box.fill("x" * 470)
    expect(count).to_have_class(re.compile(r"\bnear\b"))
    expect(count).to_have_text("· 470/500")
    box.fill("x" * 10)
    expect(count).to_be_hidden()


def test_textarea_caps_typed_input_at_500(app, server):
    box = app.get_by_label("Your question")
    box.fill("x" * 498)
    box.press_sequentially("yyyy")
    expect(box).to_have_value("x" * 498 + "yy")
    expect(app.locator("#count")).to_have_text("· 500/500")


# ---- safety ----

XSS = '<img src=x onerror="window.__xss=(window.__xss||0)+1">'


def test_html_in_question_answer_and_sources_renders_as_text(app, server):
    server.pipeline.use(answers(
        answer=f"Payload {XSS} here [S1].\n- **{XSS}** [S1]",
        citations=[Citation("S1", "d1#s0001", "https://example.org/a", f"Title {XSS}",
                            f"quote {XSS}", False)],
        pieces=[f"Draft {XSS}"]))
    ask(app, f"Question {XSS}?")
    expect_answer_rendered(app, f"Question {XSS}?")
    out = app.locator("#out")
    expect(out.locator(".answer p")).to_contain_text(f"Payload {XSS} here")
    expect(out.locator(".answer strong")).to_have_text(XSS)
    expect(out.locator(".src-title")).to_have_text(f"Title {XSS}")
    expect(out.locator("blockquote q")).to_have_text(f"quote {XSS}")
    expect(app.locator("img")).to_have_count(0)                 # nothing was parsed as HTML
    expect(app.locator("#out script")).to_have_count(0)
    assert app.evaluate("window.__xss") is None


# ---- layout ----

LONG_URL = ("https://www.auswaertiges-amt.de/de/einreiseundaufenthalt/visabestimmungen-node/"
            "studium-und-ausbildung-sperrkonto-nachweis-finanzierungsnachweis-2026")


# Elements whose right edge sticks out past the viewport (to name the culprit).
OVERFLOW_JS = """() => {
  const w = document.documentElement.clientWidth;
  const wide = [...document.querySelectorAll("body *")]
    .filter((e) => e.getBoundingClientRect().right > w + 0.5)
    .map((e) => e.tagName.toLowerCase() + (e.className ? "." + e.className : ""));
  return { scroll: document.documentElement.scrollWidth, client: w, wide: wide.slice(0, 5) };
}"""


@pytest.mark.parametrize("answer", [
    ANSWER,
    f"See {LONG_URL} for details [S1].",
], ids=["normal", "long-url-in-answer"])
def test_mobile_viewport_has_no_horizontal_scroll(browser, server, answer):
    server.pipeline.use(answers(answer=answer, citations=[
        *CITATIONS[:5],   # plus a source with a long URL, title and German compound quote
        Citation("S4", "d1#s0005", LONG_URL, "Aufenthaltserlaubnis zum Zweck des Studiums "
                 "(Studierendenvisum, Sperrkonto, Finanzierungsnachweisverfahren)",
                 "Finanzierungsnachweisverpflichtungserklärung", True)]))
    context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True,
                                  has_touch=True, device_scale_factor=3)
    try:
        page = context.new_page()
        page.goto(server.url + "/")
        before = page.evaluate(OVERFLOW_JS)
        assert before["scroll"] <= before["client"], f"scrolls sideways before asking: {before}"
        ask(page)
        expect_answer_rendered(page)
        after = page.evaluate(OVERFLOW_JS)
        assert after["scroll"] <= after["client"], f"scrolls sideways after answering: {after}"
    finally:
        context.close()


def test_health_reports_the_fake_pipeline(app, server):
    body = json.loads(app.request.get(server.url + "/health").text())
    assert body["status"] == "ok" and body["retrieval"].endswith("/fake/top8")
