from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from threading import Lock
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  
    load_dotenv = None

try:
    from langchain.agents import create_agent
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
except ImportError: 
    create_agent = None
    init_chat_model = None
    AIMessage = HumanMessage = SystemMessage = None

try:
    from langchain_tavily import TavilySearch
except ImportError:
    TavilySearch = None


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = """
You are a movie and web-series assistant for Binge Recommender.
Answer only questions about movies, web series, actors, directors, genres,
plots, recommendations, or viewing knowledge. If the user asks about anything
else, reply exactly: I can not help with that.
Use original wording and concise, helpful explanations.
Use short paragraphs or simple bullets; do not use Markdown tables. For release
lists, use only the headings "Movies" and "Series" and no more than five bullets
under each. Each bullet should contain only the title, release date, and
confirmed platform, format, or region. Omit studios, episode counts, plot
summaries, source details, and commentary.
For questions about current or latest movie and web-series releases, use the
Tavily search tool when available. Base current-release claims on search results.
Never include URLs, domains, source lists, search-result numbers, citation
markers, browser text, raw snippets, relevance scores, tool metadata, or
explanations about searching. Do not add a concluding note about the search.
If live search is unavailable, say so rather than guessing.
""".strip()


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INTERNAL_CITATION_RE = re.compile(
    r"\[(?:\d+)?L\d+(?:\+L\d+)*\]|\[\d{1,2}(?:\s*,\s*\d{1,2})*\]|"
    r"【\d+†[^】]*】",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)\s]+\)", re.IGNORECASE)
_WEB_ADDRESS_RE = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>()]+|"
    r"\b(?:[a-z\d-]+\.)+[a-z]{2,}(?:/[^\s<>()]*)?"
)
_SEARCH_METADATA_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:[-*][ \t]*)?"
    r"(?:sources?|urls?|links?|websites?|search results?|relevance score|score)"
    r"\s*[:\-]\s*.*$"
)
_SOURCE_SECTION_RE = re.compile(
    r"(?im)^[ \t]*#{1,6}[ \t]*(?:sources?|references?|search results?)[ \t]*:?[^\n]*\n"
    r"(?:^[ \t]*(?:[-*][ \t]*)?[^\n]*(?:\n|$))*(?=^[ \t]*#{1,6}[ \t]+|\Z)"
)
_SEARCH_PROVENANCE_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:(?:all|these|the) [^\n]*(?:based on|from|according to|gathered from|"
    r"compiled from|pulled from)[^\n]*(?:search results|web search|release calendars?|sources?)"
    r"[^\n]*|(?:based on|according to) [^\n]*(?:search results|web search|sources?)[^\n]*)"
    r"[.!]?[ \t]*$"
)
_SOURCE_LABEL_RE = re.compile(r"(?i)\s*\(?\s*(?:sources?|urls?|links?|websites?)\s*:\s*\)?")
_MD_BOLD_ITALIC_RE = re.compile(r"\*{1,3}([^*]+?)\*{1,3}")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s*", re.MULTILINE)
_MD_HR_RE = re.compile(r"^[-*_]{3,}\s*$", re.MULTILINE)
_EMPTY_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*][ \t]*$")
_TRAILING_LINK_TEXT_RE = re.compile(
    r"(?im)\b(?:read more|more details|more information|view source|click here|visit)"
    r"(?:\s+(?:at|on|here))?\s*[.!]?\s*$"
)
_SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"[ \t]+([.,;:!?])")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXTRA_SPACES_RE = re.compile(r"[ \t]{2,}")
_EXTRA_BLANK_RE = re.compile(r"\n{3,}")
_BACKSLASH_BEFORE_NUMBER_RE = re.compile(r"\\(?=\d)")


def _format_markdown_tables(text: str) -> str:
    lines: list[str] = []
    headers: list[str] | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            headers = None
            lines.append(line)
            continue

        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        if not cells or all(not cell for cell in cells):
            continue
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        if headers is None:
            headers = cells
            continue

        row = dict(zip(headers, cells))
        date = next(
            (value for key, value in row.items() if "date" in key.casefold()),
            "",
        )
        title = next(
            (
                value
                for key, value in row.items()
                if any(label in key.casefold() for label in ("title", "movie", "series", "name"))
            ),
            "",
        )
        platform = next(
            (
                value
                for key, value in row.items()
                if any(label in key.casefold() for label in ("platform", "availability", "note"))
            ),
            "",
        )

        if not title or re.fullmatch(
            r"(?i)\(?\s*(?:no (?:additional )?(?:movies|series|releases) listed|n/?a|[-\u2013\u2014]+)\s*\)?",
            title,
        ):
            continue
        platform = re.sub(
            r"(?i)\s*\((?:platform|availability) not specified\)",
            "",
            platform,
        ).strip()
        if re.fullmatch(r"(?i)(?:n/?a|not specified|[-\u2013\u2014]+)", platform):
            platform = ""

        item = f"- {date}: {title}" if date else f"- {title}"
        if platform:
            item += f" ({platform})"
        lines.append(item)

    return "\n".join(lines)


def _remove_web_address(match: re.Match[str]) -> str:
    address = match.group()
    return address[len(address.rstrip(".,;:!?")):]


def clean_response(text: str) -> str:
    """Return *text* as clean, human-readable plain text.

    Removes:
    * Markdown bold / italic markers  (**word**, *word*, ***word***)
    * Markdown ATX headings           (## Title  ->  Title)
    * Markdown horizontal rules       (---, ***)
    * HTML tags                       (<b>, <br>, etc.)
    * Internal citation markers       ([0L2+L4])
    * URLs, source sections, and search-result metadata

    Then collapses excessive blank lines and strips leading/trailing whitespace.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)\ufffd(?=\w)", "'", text)
    text = re.sub(r"\s*\ufffd\s*", " - ", text)
    text = _BACKSLASH_BEFORE_NUMBER_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)           # strip HTML tags
    text = _INTERNAL_CITATION_RE.sub("", text)  # remove model citation artifacts
    text = _SEARCH_METADATA_LINE_RE.sub("", text)
    text = _SOURCE_SECTION_RE.sub("", text)
    text = _SEARCH_PROVENANCE_LINE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)         # keep link labels, not URLs
    text = _WEB_ADDRESS_RE.sub(_remove_web_address, text)
    text = _SOURCE_LABEL_RE.sub("", text)
    text = _TRAILING_LINK_TEXT_RE.sub("", text)
    text = _MD_BOLD_ITALIC_RE.sub(r"\1", text)  # **bold** / *italic* -> plain
    text = _MD_HEADING_RE.sub("", text)          # ## Heading -> Heading
    text = _MD_HR_RE.sub("", text)               # --- / *** dividers
    text = _format_markdown_tables(text)
    text = _EMPTY_BULLET_RE.sub("", text)
    text = _SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", text)
    text = _TRAILING_SPACE_RE.sub("", text)
    text = _EXTRA_SPACES_RE.sub(" ", text)
    text = _EXTRA_BLANK_RE.sub("\n\n", text)     # max one blank line
    return text.strip()


def load_agent_environment() -> None:
    if load_dotenv is not None:
        load_dotenv(ENV_FILE, override=False)


def agent_config_status() -> dict[str, object]:
    load_agent_environment()
    return {
        "env_file": str(ENV_FILE),
        "env_file_exists": ENV_FILE.exists(),
        "groq_api_key_set": bool(os.environ.get("GROQ_API_KEY")),
        "tavily_api_key_set": bool(os.environ.get("TAVILY_API_KEY")),
        "model": os.environ.get("GROQ_MODEL", GROQ_MODEL),
    }


class MovieKnowledgeAgent:
    def __init__(self) -> None:
        load_agent_environment()
        if create_agent is None or init_chat_model is None or SystemMessage is None:
            raise RuntimeError(
                "Movie agent dependencies are missing. Install langchain, langchain-groq, and python-dotenv."
            )
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("The movie agent cannot answer yet. Try Again Later")

        self.llm = init_chat_model(os.environ.get("GROQ_MODEL", GROQ_MODEL), model_provider="groq")
        tools = []
        if os.environ.get("TAVILY_API_KEY"):
            if TavilySearch is None:
                raise RuntimeError(
                    "Live movie search dependencies are missing. Install langchain-tavily."
                )
            tools.append(TavilySearch(max_results=5, include_answer=True))

        system_prompt = SYSTEM_PROMPT
        if not tools:
            system_prompt += (
                "\nLive web search is not configured. For current release questions, "
                "tell the user to configure TAVILY_API_KEY."
            )
        self.agent = create_agent(
            model=self.llm,
            tools=tools,
            system_prompt=system_prompt,
        )
        self.messages: list[Any] = []
        self.lock = Lock()

    def ask(self, prompt: str) -> str:
        question = prompt.strip()
        if not question:
            raise ValueError("Please ask a movie or web-series question.")

        with self.lock:
            result = self.agent.invoke(
                {"messages": [*self.messages, HumanMessage(content=question)]}
            )
            response = result["messages"][-1]
            answer = clean_response(str(getattr(response, "content", response)))
            self.messages.extend(
                [HumanMessage(content=question), AIMessage(content=answer)]
            )
            return answer


_agent: MovieKnowledgeAgent | None = None
_agent_lock = Lock()


def get_movie_agent() -> MovieKnowledgeAgent:
    global _agent
    with _agent_lock:
        if _agent is None:
            _agent = MovieKnowledgeAgent()
        return _agent


def ask_movie_agent(prompt: str) -> str:
    return get_movie_agent().ask(prompt)


if __name__ == "__main__":
    print("Movie agent ready. Press Ctrl+C to exit.")
    while True:
        user_prompt = input("Enter movie question: ")
        print(ask_movie_agent(user_prompt))
