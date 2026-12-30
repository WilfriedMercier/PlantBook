import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/build-plant-catalog.py"
spec = importlib.util.spec_from_file_location("plant_catalog", SCRIPT)
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


def claim(value, rank="normal"):
    return {"rank": rank, "mainsnak": {"snaktype": "value", "datavalue": {"value": value}}}


class PlantCatalogTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = catalog.open_catalog(Path(self.directory.name) / "catalog.sqlite")

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def test_discovers_continuations_deduplicates_and_checks_species_rank(self):
        calls = []

        def fake_api(endpoint, **params):
            calls.append(params)
            if params.get("list") == "categorymembers":
                if "cmcontinue" not in params:
                    return {
                        "query": {"categorymembers": [
                            {"pageid": 1, "ns": 0, "title": "Basilic (plante)"},
                            {"pageid": 2, "ns": 0, "title": "Spathiphyllum"},
                            {"pageid": 9, "ns": 14, "title": "Catégorie:Autre"},
                        ]},
                        "continue": {"continue": "-||", "cmcontinue": "next"},
                    }
                return {"query": {"categorymembers": [
                    {"pageid": 1, "ns": 0, "title": "Basilic (plante)"},
                    {"pageid": 3, "ns": 0, "title": "Plante inconnue"},
                ]}}
            if params.get("prop") == "pageprops|info":
                pages = {
                    1: {"pageid": 1, "title": "Basilic (plante)", "pageprops": {"wikibase_item": "Q1"}},
                    2: {"pageid": 2, "title": "Spathiphyllum", "pageprops": {"wikibase_item": "Q2"}},
                    3: {"pageid": 3, "title": "Plante inconnue"},
                }
                return {"query": {"pages": [pages[int(i)] for i in params["pageids"].split("|")]}}
            if params.get("action") == "wbgetentities":
                entities = {
                    "Q1": {"claims": {"P105": [claim({"id": "Q7432"})], "P225": [claim("Ocimum basilicum")]}},
                    "Q2": {"claims": {"P105": [claim({"id": "Q34740"})]}},
                }
                return {"entities": {item: entities[item] for item in params["ids"].split("|")}}
            raise AssertionError(params)

        with patch.object(catalog, "api_request", side_effect=fake_api):
            catalog.build_catalog(self.db, max_categories=1)
        species = self.db.execute("SELECT * FROM species").fetchall()
        self.assertEqual(len(species), 1)
        self.assertEqual(species[0]["scientific_name"], "Ocimum basilicum")
        self.assertEqual(species[0]["page_url"], "https://fr.wikipedia.org/wiki/Basilic_(plante)")
        statuses = dict(self.db.execute("SELECT page_id, status FROM candidates"))
        self.assertEqual(statuses, {1: "species", 2: "not_species", 3: "unverified"})
        self.assertTrue(any(call.get("cmcontinue") == "next" and call.get("continue") == "-||" for call in calls))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM categories WHERE complete = 0").fetchone()[0], 1)

    def test_interrupted_enrichment_resumes_without_losing_candidates(self):
        def discover(endpoint, **params):
            if params.get("list") == "categorymembers":
                return {"query": {"categorymembers": [{"pageid": 1, "ns": 0, "title": "Basilic"}]}}
            raise RuntimeError("temporary network failure")

        with patch.object(catalog, "api_request", side_effect=discover):
            with self.assertRaisesRegex(RuntimeError, "temporary network failure"):
                catalog.build_catalog(self.db)
        self.assertEqual(self.db.execute("SELECT status FROM candidates").fetchone()[0], "pending")
        self.assertEqual(self.db.execute("SELECT complete FROM categories").fetchone()[0], 1)

        def resume(endpoint, **params):
            if params.get("prop") == "pageprops|info":
                return {"query": {"pages": [
                    {"pageid": 1, "title": "Basilic", "pageprops": {"wikibase_item": "Q1"}}
                ]}}
            if params.get("action") == "wbgetentities":
                return {"entities": {"Q1": {"claims": {"P105": [claim({"id": "Q7432"})]}}}}
            raise AssertionError("A completed category must not be fetched again")

        with patch.object(catalog, "api_request", side_effect=resume):
            catalog.build_catalog(self.db)
        self.assertEqual(self.db.execute("SELECT title FROM species").fetchone()[0], "Basilic")

    def test_redirects_discover_the_canonical_species_once(self):
        self.db.execute("INSERT INTO candidates (page_id, title) VALUES (10, 'Nom scientifique')")
        self.db.commit()

        def fake_api(endpoint, **params):
            if params.get("prop") == "pageprops|info":
                if params["pageids"] == "10":
                    return {"query": {"pages": [
                        {"pageid": 10, "title": "Nom scientifique", "redirect": True}
                    ]}}
                return {"query": {"pages": [
                    {"pageid": 11, "title": "Nom français", "pageprops": {"wikibase_item": "Q1"}}
                ]}}
            if params.get("redirects") == "1":
                return {"query": {
                    "redirects": [{"from": "Nom scientifique", "to": "Nom français"}],
                    "pages": [{"pageid": 11, "ns": 0, "title": "Nom français"}],
                }}
            if params.get("action") == "wbgetentities":
                return {"entities": {"Q1": {"claims": {"P105": [claim({"id": "Q7432"})]}}}}
            raise AssertionError(params)

        with patch.object(catalog, "api_request", side_effect=fake_api):
            self.assertEqual(catalog.process_candidates(self.db), 1)
            self.assertEqual(catalog.process_candidates(self.db), 1)
        species = self.db.execute("SELECT page_id, title, page_url FROM species").fetchall()
        self.assertEqual(len(species), 1)
        self.assertEqual(tuple(species[0]), (11, "Nom français", "https://fr.wikipedia.org/wiki/Nom_fran%C3%A7ais"))

    def test_claim_rank_and_incomplete_api_responses(self):
        entity = {"claims": {"P105": [
            claim({"id": "Q7432"}, "deprecated"),
            claim({"id": "Q34740"}, "normal"),
            claim({"id": "Q7432"}, "preferred"),
        ]}}
        self.assertEqual(catalog.best_values(entity, "P105"), [{"id": "Q7432"}])
        self.db.execute("INSERT INTO candidates (page_id, title) VALUES (1, 'Basilic')")
        self.db.commit()
        with patch.object(catalog, "api_request", return_value={"query": {"pages": []}}):
            with self.assertRaisesRegex(RuntimeError, "incomplete page metadata"):
                catalog.process_candidates(self.db)
        self.assertEqual(self.db.execute("SELECT status FROM candidates").fetchone()[0], "pending")


if __name__ == "__main__":
    unittest.main()
