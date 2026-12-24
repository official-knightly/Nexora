"""
A small research bot that researches with Google and checks other sources.

Usage:
  py main.py "who invented the telephone"
  py main.py
"""
import math
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser

from selenium import webdriver
from selenium.webdriver.common.by import By


STOP = set(
    "a an the is are was were of in on at to for and or by with from as "
    "it this that be has have had what who when where which how why do "
    "does did".split()
)
UA = "Mozilla/5.0 (compatible; MiniResearchBot/1.0)"


class TextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.text.append(data.strip())


def fetch(url, limit=1_500_000):
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=15) as response:
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type:
            return ""
        return response.read(limit).decode("utf-8", "ignore")


def tokenize(text):
    return [
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP
    ]


def passages_from(url):
    try:
        parser = TextParser()
        parser.feed(fetch(url))
    except Exception as error:
        print("  skip", url, "-", str(error)[:80])
        return []

    sentences = re.split(r"(?<=[.!?])\s+", " ".join(parser.text))
    passages = []
    for index in range(0, len(sentences), 3):
        chunk = " ".join(sentences[index:index + 3])
        if len(chunk) > 40:
            passages.append({"url": url, "text": chunk})
    return passages


def bm25_rank(passages, query, k=3, k1=1.5, b=0.75):
    term_frequencies = [Counter(tokenize(passage["text"])) for passage in passages]
    lengths = [sum(frequencies.values()) for frequencies in term_frequencies]
    average_length = sum(lengths) / max(len(lengths), 1)
    document_frequency = Counter()
    for frequencies in term_frequencies:
        document_frequency.update(frequencies.keys())

    document_count = len(passages)
    scored = []
    for index, frequencies in enumerate(term_frequencies):
        score = 0.0
        for word in tokenize(query):
            term_frequency = frequencies[word]
            if term_frequency:
                document_frequency_for_word = document_frequency[word]
                inverse_document_frequency = math.log(
                    1
                    + (document_count - document_frequency_for_word + 0.5)
                    / (document_frequency_for_word + 0.5)
                )
                denominator = term_frequency + k1 * (
                    1 - b + b * lengths[index] / average_length
                )
                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (k1 + 1)
                    / denominator
                )
        if score > 0:
            scored.append((score, index))

    scored.sort(reverse=True)
    return [passages[index] for _, index in scored[:k]]


def browser_factories():
    chrome_options = webdriver.ChromeOptions()
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("--incognito")
    chrome_options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    edge_options = webdriver.EdgeOptions()
    edge_options.add_argument("--headless=new")
    edge_options.add_argument("--disable-blink-features=AutomationControlled")
    edge_options.add_argument("--inprivate")
    edge_options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    firefox_options = webdriver.FirefoxOptions()
    firefox_options.add_argument("-headless")
    firefox_options.set_preference(
        "general.useragent.override",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) "
        "Gecko/20100101 Firefox/133.0",
    )

    return (
        ("Chrome", lambda: webdriver.Chrome(options=chrome_options)),
        ("Edge", lambda: webdriver.Edge(options=edge_options)),
        ("Firefox", lambda: webdriver.Firefox(options=firefox_options)),
    )


def browser_name(driver):
    name = driver.capabilities.get("browserName", "").lower()
    if "edge" in name:
        return "Edge"
    if "firefox" in name:
        return "Firefox"
    if "chrome" in name:
        return "Chrome"
    return name


def start_browser(excluded=(), required=True):
    excluded = set(excluded)
    for name, make_driver in browser_factories():
        if name in excluded:
            continue
        try:
            driver = make_driver()
            print(f"Using {name}" if name == "Chrome" else f"Using headless {name}")
            return driver
        except Exception as error:
            print(f"{name} not usable: {str(error)[:100]}")
    if required:
        sys.exit("No Chrome, Edge, or Firefox could be started.")
    return None


def google_ai_overview(driver):
    labels = driver.find_elements(
        By.XPATH,
        "//*[normalize-space()='AI Overview']",
    )
    for label in labels:
        container = label
        for _ in range(6):
            try:
                container = container.find_element(By.XPATH, "..")
            except Exception:
                break
            text = re.sub(r"\s+", " ", container.text).strip()
            if 120 <= len(text) <= 5000:
                return text
    return ""


def google_search(driver, query, number=6):
    driver.get("https://www.google.com/search?q=" + urllib.parse.quote(query))
    time.sleep(2)
    page = driver.page_source.lower()
    if "consent.google" in driver.current_url:
        for button_text in ("Accept all", "I agree", "Accept"):
            try:
                button = driver.find_element(
                    By.XPATH,
                    f"//button[contains(normalize-space(.), '{button_text}')]",
                )
                button.click()
                time.sleep(1)
                break
            except Exception:
                continue

    if "unusual traffic" in page or "captcha" in page:
        return []

    urls = []
    for heading in driver.find_elements(By.CSS_SELECTOR, "h3"):
        try:
            link = heading.find_element(By.XPATH, "./ancestor::a")
            href = link.get_attribute("href")
        except Exception:
            continue
        if (
            href
            and href.startswith("http")
            and "google." not in urllib.parse.urlparse(href).netloc
            and href not in urls
        ):
            urls.append(href)
    return urls[:number]


def browser_search(driver, query, number=6):
    engines = (
        (
            "DuckDuckGo",
            "https://duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query),
            "#links .result__a",
        ),
        (
            "Bing",
            "https://www.bing.com/search?q=" + urllib.parse.quote_plus(query),
            "li.b_algo h2 a",
        ),
        (
            "Brave",
            "https://search.brave.com/search?q=" + urllib.parse.quote_plus(query),
            "a.snippet-title",
        ),
        (
            "Yahoo",
            "https://search.yahoo.com/search?p=" + urllib.parse.quote_plus(query),
            "h3 a",
        ),
    )

    for engine_name, url, selector in engines:
        try:
            driver.get(url)
            time.sleep(1)
            page = driver.page_source.lower()
            if "captcha" in page or "challenge" in page:
                print(f"  {engine_name} blocked; trying next...")
                continue

            urls = []
            for link in driver.find_elements(By.CSS_SELECTOR, selector):
                href = link.get_attribute("href")
                if (
                    href
                    and href.startswith("http")
                    and "duckduckgo.com" not in href
                    and "bing.com" not in href
                    and "brave.com" not in href
                    and "search.yahoo.com" not in href
                    and href not in urls
                ):
                    urls.append(href)
            if urls:
                print(f"  using browser {engine_name}")
                return urls[:number]
            print(f"  browser {engine_name} returned no results")
        except Exception as error:
            print(f"  browser {engine_name} failed: {str(error)[:80]}")
    return []


def fallback_search(query, number=6):
    engines = (
        (
            "DuckDuckGo",
            "https://html.duckduckgo.com/html/",
            urllib.parse.urlencode({"q": query}).encode(),
        ),
        (
            "Bing",
            "https://www.bing.com/search?q=" + urllib.parse.quote(query),
            None,
        ),
        (
            "Brave",
            "https://search.brave.com/search?q=" + urllib.parse.quote(query),
            None,
        ),
        (
            "Yahoo",
            "https://search.yahoo.com/search?p=" + urllib.parse.quote(query),
            None,
        ),
    )

    for engine_name, url, data in engines:
        try:
            request = urllib.request.Request(
                url,
                data=data,
                headers={
                    "User-Agent": UA,
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
            with urllib.request.urlopen(request, timeout=15) as response:
                html = response.read(1_500_000).decode("utf-8", "ignore")

            urls = []
            if engine_name == "DuckDuckGo":
                hrefs = re.findall(r'class="result__a"[^>]*href="([^"]+)"', html)
            elif engine_name == "Bing":
                hrefs = re.findall(r'<li class="b_algo".*?<a href="([^"]+)"', html, re.S)
            elif engine_name == "Brave":
                hrefs = re.findall(
                    r'<a[^>]+(?:class="[^"]*snippet-title[^"]*"|class="[^"]*title[^"]*")[^>]+href="([^"]+)"',
                    html,
                    re.S,
                )
            else:
                hrefs = re.findall(r'<h3[^>]*>.*?<a[^>]+href="([^"]+)"', html, re.S)

            for href in hrefs:
                if "uddg=" in href:
                    href = urllib.parse.parse_qs(
                        urllib.parse.urlparse(href).query
                    )["uddg"][0]
                elif href.startswith("//"):
                    href = "https:" + href
                href = href.replace("&amp;", "&")
                if href.startswith("http") and href not in urls:
                    urls.append(href)
            if urls:
                print(f"  using {engine_name}")
                return urls[:number]
            print(f"  {engine_name} returned no results")
        except Exception as error:
            print(f"  {engine_name} failed: {str(error)[:80]}")

    try:
        api_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "utf8": 1,
                }
            )
        )
        request = urllib.request.Request(
            api_url,
            headers={"User-Agent": UA},
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            results = json.loads(response.read().decode("utf-8"))
        urls = [
            "https://en.wikipedia.org/wiki/"
            + urllib.parse.quote_plus(result["title"].replace(" ", "_"))
            for result in results.get("query", {}).get("search", [])
        ]
        if urls:
            print("  using Wikipedia")
            return urls[:number]
        print("  Wikipedia returned no results")
    except Exception as error:
        print(f"  Wikipedia failed: {str(error)[:80]}")
    return []


def wikipedia_answer(question, number=3):
    api_url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": question,
                "gsrlimit": number,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "format": "json",
                "utf8": 1,
            }
        )
    )
    request = urllib.request.Request(api_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=15) as response:
        data = json.loads(response.read().decode("utf-8"))

    passages = []
    for page in data.get("query", {}).get("pages", {}).values():
        title = page.get("title", "")
        extract = page.get("extract", "").strip()
        if not extract:
            continue
        title_url = (
            "https://en.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"), safe="/")
        )
        sentences = re.split(r"(?<=[.!?])\s+", extract)
        excerpt = re.sub(r"\s+", " ", " ".join(sentences[:3])).strip()
        if len(excerpt) >= 40:
            passages.append({"url": title_url, "text": excerpt})
    return passages


def clean_answer_sentence(sentence):
    sentence = re.sub(r"\[[0-9]+\]", "", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence


def rank_answer_passages(passages, question, limit=5):
    query_terms = set(tokenize(question))
    ranked = []
    for index, passage in enumerate(passages):
        text = passage["text"].lower()
        terms = set(tokenize(text))
        score = len(query_terms & terms) * 3
        score += sum(text.count(term) for term in query_terms)
        if "invented" in text or "invention" in text:
            score += 2
        if "patent" in text or "patenting" in text:
            score += 3
        if "credited" in text:
            score += 4
        if "who " in question.lower() and "person" not in text:
            score += 1
        ranked.append((score, index))
    ranked.sort(reverse=True)
    return [passages[index] for _, index in ranked[:limit]]


def research(question, driver=None):
    print("Researching...")
    summary_passages = []
    try:
        summary_passages = wikipedia_answer(question)
    except Exception as error:
        print("  Wikipedia summaries unavailable:", str(error)[:80])

    urls = []
    overview = ""
    if driver is not None:
        try:
            urls = google_search(driver, question)
        except Exception as error:
            print("  Google search failed:", str(error)[:80])
        try:
            overview = google_ai_overview(driver)
            if overview:
                print("  Google AI Overview found; checking it against source pages.")
        except Exception as error:
            print("  Google AI Overview unavailable:", str(error)[:80])
        if not urls:
            urls = browser_search(driver, question)

        tried_browsers = {browser_name(driver)}
        while not urls and len(tried_browsers) < len(browser_factories()):
            alternate = start_browser(excluded=tried_browsers, required=False)
            if alternate is None:
                break
            tried_browsers.add(browser_name(alternate))
            try:
                print(f"  Retrying search with {browser_name(alternate)}...")
                try:
                    urls = google_search(alternate, question)
                except Exception as error:
                    print("  Google search failed:", str(error)[:80])
                if not overview:
                    try:
                        overview = google_ai_overview(alternate)
                    except Exception as error:
                        print("  Google AI Overview unavailable:", str(error)[:80])
                if not urls:
                    urls = browser_search(alternate, question)
            finally:
                alternate.quit()

    try:
        extra_urls = fallback_search(question)
        for url in extra_urls:
            if url not in urls:
                urls.append(url)
    except Exception as error:
        print("  Direct search failed:", str(error)[:80])

    passages = list(summary_passages)
    for url in urls:
        print("  reading", url)
        found = passages_from(url)
        if not found and driver is not None:
            try:
                driver.get(url)
                parser = TextParser()
                parser.feed(driver.page_source)
                sentences = re.split(r"(?<=[.!?])\s+", " ".join(parser.text))
                found = [
                    {"url": url, "text": " ".join(sentences[index:index + 3])}
                    for index in range(0, len(sentences), 3)
                    if len(" ".join(sentences[index:index + 3])) > 40
                ]
            except Exception as error:
                print("  skip", url, "-", str(error)[:80])
        elif not found:
            print("  skip", url, "- page could not be fetched")
        passages.extend(found)

    ranking_query = question
    if overview:
        overview_terms = tokenize(overview[:800])
        ranking_query += " " + " ".join(dict.fromkeys(overview_terms))
    top = bm25_rank(passages, ranking_query, k=5)
    if not top:
        return "I read the pages but found nothing relevant."

    lines = []
    seen = set()
    for heading in top:
        sentence = clean_answer_sentence(heading["text"])
        if len(sentence) < 40 or sentence.lower() in seen:
            continue
        seen.add(sentence.lower())
        lines.append(f"- {sentence}\n  (source: {heading['url']})")
        if len(lines) == 3:
            break
    if not lines:
        return "I read the pages but found no complete answer."
    return "\n".join(lines)


def safe_print(text):
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    sys.stdout.write(text.encode(encoding, errors="replace").decode(encoding))
    sys.stdout.write("\n")


if __name__ == "__main__":
    driver = start_browser(required=False)
    try:
        if len(sys.argv) > 1:
            safe_print(research(" ".join(sys.argv[1:]), driver))
        else:
            while True:
                question = input("\nYou: ").strip()
                if question in ("", "exit", "quit"):
                    break
                safe_print(research(question, driver))
    finally:
        if driver is not None:
            driver.quit()
