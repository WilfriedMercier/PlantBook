#!/usr/bin/env python3
"""Build a resumable catalogue of French Wikipedia plant-species pages."""

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = ROOT / "models/plant-species.sqlite"
WIKIPEDIA_API = "https://fr.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
ROOT_CATEGORY = "Catégorie:Espèce de plantes"
USER_AGENT = "PlantBook/0.0.1 (offline plant reference)"
SPECIES_RANK = "Q7432"
BATCH_SIZE = 50


def api_request(endpoint: str, **parameters: str) -> dict:
    params = {"format": "json", "formatversion": "2", "maxlag": "5", **parameters}
    request = Request(
        f"{endpoint}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    for attempt in range(5):
        time.sleep(0.2)
        try:
            with urlopen(request, timeout=60) as response:
                data = json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            retry_after = error.headers.get("Retry-After", "")
            delay = min(int(retry_after), 60) if retry_after.isdigit() else 2 ** attempt
            print(f"HTTP {error.code}; retrying in {delay}s", file=sys.stderr)
            time.sleep(delay)
            continue
        except (URLError, TimeoutError) as error:
            if attempt == 4:
                raise
            delay = 2 ** attempt
            print(f"Request failed ({error}); retrying in {delay}s", file=sys.stderr)
            time.sleep(delay)
            continue
        if "error" in data:
            if data["error"].get("code") == "maxlag" and attempt < 4:
                delay = 2 ** attempt
                print(f"Wikimedia replication lag; retrying in {delay}s", file=sys.stderr)
                time.sleep(delay)
                continue
            raise RuntimeError(f"Wikimedia API error: {data['error']}")
        return data
    raise RuntimeError("Wikimedia request exhausted its retries.")


def open_catalog(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS categories (
            title TEXT PRIMARY KEY,
            continuation TEXT,
            complete INTEGER NOT NULL DEFAULT 0 CHECK (complete IN (0, 1))
        );
        CREATE TABLE IF NOT EXISTS candidates (
            page_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'species', 'not_species', 'unverified', 'missing'))
        );
        CREATE TABLE IF NOT EXISTS species (
            page_id INTEGER PRIMARY KEY REFERENCES candidates(page_id),
            title TEXT NOT NULL,
            page_url TEXT NOT NULL,
            wikidata_id TEXT NOT NULL,
            scientific_name TEXT,
            catalogued_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS candidates_status ON candidates(status);
        CREATE TABLE IF NOT EXISTS catalog_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    with db:
        db.execute("INSERT OR IGNORE INTO categories (title) VALUES (?)", (ROOT_CATEGORY,))
        if not db.execute("SELECT 1 FROM catalog_metadata WHERE key = 'redirect_resolution'").fetchone():
            db.execute("UPDATE candidates SET status = 'pending' WHERE status = 'unverified'")
            db.execute("INSERT INTO catalog_metadata (key, value) VALUES ('redirect_resolution', '1')")
    return db


def discover_category_page(db: sqlite3.Connection, category: sqlite3.Row) -> bool:
    parameters = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category["title"],
        "cmtype": "page|subcat",
        "cmlimit": "500",
    }
    if category["continuation"]:
        parameters.update(json.loads(category["continuation"]))
    data = api_request(WIKIPEDIA_API, **parameters)
    members = data["query"]["categorymembers"]
    continuation = data.get("continue")
    with db:
        for member in members:
            if member["ns"] == 14:
                db.execute(
                    "INSERT OR IGNORE INTO categories (title) VALUES (?)",
                    (member["title"],),
                )
            elif member["ns"] == 0:
                db.execute(
                    "INSERT OR IGNORE INTO candidates (page_id, title) VALUES (?, ?)",
                    (member["pageid"], member["title"]),
                )
        db.execute(
            "UPDATE categories SET continuation = ?, complete = ? WHERE title = ?",
            (json.dumps(continuation) if continuation else None, int(not continuation), category["title"]),
        )
    return not continuation


def best_values(entity: dict, property_id: str) -> list:
    claims = entity.get("claims", {}).get(property_id, [])
    preferred = [claim for claim in claims if claim.get("rank") == "preferred"]
    active = preferred or [claim for claim in claims if claim.get("rank") == "normal"]
    return [
        claim["mainsnak"]["datavalue"]["value"]
        for claim in active
        if claim.get("mainsnak", {}).get("snaktype") == "value"
        and "datavalue" in claim["mainsnak"]
    ]


def process_candidates(db: sqlite3.Connection) -> int:
    candidates = db.execute(
        "SELECT page_id, title FROM candidates WHERE status = 'pending' ORDER BY page_id LIMIT ?",
        (BATCH_SIZE,),
    ).fetchall()
    if not candidates:
        return 0
    page_data = api_request(
        WIKIPEDIA_API,
        action="query",
        prop="pageprops|info",
        ppprop="wikibase_item",
        pageids="|".join(str(row["page_id"]) for row in candidates),
    )
    pages = {page["pageid"]: page for page in page_data["query"]["pages"] if "pageid" in page}
    if set(pages) != {row["page_id"] for row in candidates}:
        raise RuntimeError("Wikipedia returned an incomplete page metadata batch.")
    redirects = [page for page in pages.values() if page.get("redirect")]
    redirect_targets = []
    if redirects:
        redirect_data = api_request(
            WIKIPEDIA_API,
            action="query",
            prop="pageprops",
            ppprop="wikibase_item",
            pageids="|".join(str(page["pageid"]) for page in redirects),
            redirects="1",
        )
        redirect_map = {entry["from"]: entry["to"] for entry in redirect_data["query"].get("redirects", [])}
        targets = {page["title"]: page for page in redirect_data["query"]["pages"]}
        for page in redirects:
            title = page["title"]
            seen = set()
            while title in redirect_map and title not in seen:
                seen.add(title)
                title = redirect_map[title]
            if title in seen or title not in targets:
                raise RuntimeError(f"Wikipedia returned an unresolved redirect: {page['title']}")
            target = targets[title]
            if not target.get("missing") and target["ns"] == 0:
                redirect_targets.append(target)
    item_ids = sorted({
        page.get("pageprops", {}).get("wikibase_item")
        for page in pages.values()
        if not page.get("redirect") and page.get("pageprops", {}).get("wikibase_item")
    })
    entities = {}
    if item_ids:
        data = api_request(
            WIKIDATA_API,
            action="wbgetentities",
            ids="|".join(item_ids),
            props="claims",
        )
        entities = data["entities"]
        if not set(item_ids).issubset(entities):
            raise RuntimeError("Wikidata returned an incomplete entity metadata batch.")

    with db:
        for target in redirect_targets:
            db.execute(
                "INSERT OR IGNORE INTO candidates (page_id, title) VALUES (?, ?)",
                (target["pageid"], target["title"]),
            )
        for candidate in candidates:
            page = pages[candidate["page_id"]]
            if page.get("missing"):
                status = "missing"
            elif page.get("redirect"):
                status = "not_species"
            else:
                item_id = page.get("pageprops", {}).get("wikibase_item")
                entity = entities.get(item_id, {})
                ranks = {
                    value["id"]
                    for value in best_values(entity, "P105")
                    if isinstance(value, dict) and "id" in value
                }
                if ranks == {SPECIES_RANK}:
                    names = [
                        value for value in best_values(entity, "P225")
                        if isinstance(value, str) and value
                    ]
                    title = page["title"]
                    url = "https://fr.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()")
                    db.execute(
                        """INSERT INTO species (page_id, title, page_url, wikidata_id, scientific_name)
                           VALUES (?, ?, ?, ?, ?)
                           ON CONFLICT(page_id) DO UPDATE SET title=excluded.title,
                             page_url=excluded.page_url, wikidata_id=excluded.wikidata_id,
                             scientific_name=excluded.scientific_name, catalogued_at=CURRENT_TIMESTAMP""",
                        (candidate["page_id"], title, url, item_id, names[0] if names else None),
                    )
                    status = "species"
                elif not ranks or SPECIES_RANK in ranks:
                    status = "unverified"
                else:
                    status = "not_species"
                db.execute("UPDATE candidates SET title = ? WHERE page_id = ?", (page["title"], candidate["page_id"]))
            db.execute("UPDATE candidates SET status = ? WHERE page_id = ?", (status, candidate["page_id"]))
    return len(candidates)


def build_catalog(db: sqlite3.Connection, max_categories: int | None = None) -> None:
    completed = 0
    while True:
        processed = process_candidates(db)
        if processed:
            continue
        if max_categories is not None and completed >= max_categories:
            break
        category = db.execute(
            "SELECT title, continuation FROM categories WHERE complete = 0 ORDER BY rowid LIMIT 1"
        ).fetchone()
        if category is None:
            break
        if discover_category_page(db, category):
            completed += 1
            while process_candidates(db):
                pass
            count = db.execute("SELECT COUNT(*) FROM species").fetchone()[0]
            remaining = db.execute("SELECT COUNT(*) FROM categories WHERE complete = 0").fetchone()[0]
            print(f"Completed {category['title']}; {count} species, {remaining} categories remaining", flush=True)

    counts = dict(db.execute("SELECT status, COUNT(*) FROM candidates GROUP BY status").fetchall())
    remaining = db.execute("SELECT COUNT(*) FROM categories WHERE complete = 0").fetchone()[0]
    print(f"Catalogue: {counts.get('species', 0)} species; candidates: {counts}; categories remaining: {remaining}")


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DATABASE, help="SQLite output path")
    parser.add_argument(
        "--max-categories", type=positive_int,
        help="stop after completing this many categories; rerun to resume",
    )
    args = parser.parse_args()
    db = open_catalog(args.db)
    try:
        build_catalog(db, args.max_categories)
    finally:
        db.close()


if __name__ == "__main__":
    main()
