"""The same tools offered through MCP and LangGraph, and a browser that uses the web app."""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from mcp.server.mcpserver import MCPServer

from atlas.checker.steps import check_working
from atlas.tutor.answer import answer
from atlas.tutor.retrieve import Index


def mcp_server(index: Index) -> MCPServer:
    """An MCP server exposing two read-only tools."""
    server = MCPServer("atlas")

    @server.tool()
    def search_textbook(query: str) -> str:
        """Quote the textbook, or say it is not covered."""
        return answer(index, query[:500]).text

    @server.tool()
    def check_steps(question: str, lines: list[str]) -> list[str]:
        """Mark each line of working right or wrong."""
        return [f"{m.line}: {m.correct}" for m in check_working(question, lines)]

    return server


class Turn(TypedDict):
    message: str
    reply: str


def graph(index: Index) -> Any:
    """Route to marking or searching, as a LangGraph state graph."""

    def mark(state: Turn) -> dict[str, str]:
        first, *rest = state["message"].splitlines()
        wrong = [m.line for m in check_working(first, rest) if not m.correct]
        return {"reply": f"Check: {wrong[0]}" if wrong else "Every line is right."}

    def search(state: Turn) -> dict[str, str]:
        return {"reply": answer(index, state["message"]).text}

    builder = StateGraph(Turn)
    builder.add_node("mark", mark)
    builder.add_node("search", search)
    builder.add_conditional_edges(START, lambda s: "mark" if "\n" in s["message"] else "search")
    builder.add_edge("mark", END)
    builder.add_edge("search", END)
    return builder.compile()


def browse_and_ask(url: str, question: str, chromium: str) -> str:
    """Computer use, narrowly: open the app in a real browser, type, click and read."""
    from playwright.sync_api import sync_playwright

    if not url.startswith(("http://127.0.0.1", "http://localhost")):
        raise ValueError("this browser agent only visits the local app")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium)
        try:
            page = browser.new_page()
            page.goto(url)
            page.fill("#q", question)
            page.click("#ask button")
            page.wait_for_function("document.querySelector('#reply').textContent.length > 0")
            return str(page.inner_text("#reply"))
        finally:
            browser.close()
