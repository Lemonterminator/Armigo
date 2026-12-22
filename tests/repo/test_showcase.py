"""The showcase site: shared navigation, links, anchors and translations of the seven pages."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = ("index", "overview", "sim", "agent", "policy", "inference", "learn")
REDIRECTS = ("stage1", "stage2", "stage3", "defect", "inventory")
CJK = re.compile(r"[　-〿一-鿿＀-￯]")
# Sections that other sites may link to. Never rename one without leaving the old id in place.
ANCHORS = {
	"index": "top decision replay results explore contact collaborate",
	"overview": "top architecture step-1 step-2 step-3 step-4 step-5 step-6 timeline evaluation falsified",
	"sim": "engines bowl gripper teacher stress",
	"agent": "calibration coarse-locate wrist-refine views detector decide rounds evaluation defect-detect",
	"policy": "input act smolvla system limits negative-results renderers",
	"inference": "inf-overview inf-cuda-graph inf-transport inf-fusion inf-quant",
	"learn": "platform motion vision calibration agent learning inference digital-twin ik handeye act smolvla grpo dsrl",
}


class Page(HTMLParser):
	"""Collects ids, references and the Chinese strings that prefs.js would translate."""

	def __init__(self, name: str) -> None:
		super().__init__()
		self.name, self.ids, self.refs, self.chinese = name, [], [], set()
		self.scripts, self.skip, self.depth_title = [], 0, False
		self.source = (ROOT / f"{name}.html").read_text(encoding="utf-8")
		self.feed(self.source)

	def handle_starttag(self, tag, attrs):
		a = dict(attrs)
		if a.get("id"):
			self.ids.append(a["id"])
		self.refs += [a[k] for k in ("href", "src", "poster", "data-zoom", "data-left", "data-right") if a.get(k)]
		if tag == "script" and a.get("src"):
			self.scripts.append(a["src"].split("?")[0])
		if tag in ("script", "style"):
			self.skip += 1
		self.chinese |= {
			_norm(a[k]) for k in ("alt", "aria-label", "title", "placeholder") if CJK.search(a.get(k) or "")
		}
		if a.get("data-zh"):
			self.chinese.add(_norm(a["data-zh"]))

	def handle_endtag(self, tag):
		if tag in ("script", "style"):
			self.skip -= 1

	def handle_data(self, data):
		if not self.skip and CJK.search(data):
			self.chinese.add(_norm(data))


def _norm(text: str) -> str:
	return re.sub(r"\s+", " ", text).strip()


def _dictionary(page: Page) -> set[str]:
	keys = set()
	for script in page.scripts:
		if "/en-" in script:
			text = (ROOT / script).read_text(encoding="utf-8")
			keys |= {json.loads(k) for k in re.findall(r'^\s*("(?:[^"\\]|\\.)*")\s*:', text, re.M)}
	return keys


@pytest.fixture(scope="module")
def pages() -> dict[str, Page]:
	return {name: Page(name) for name in PAGES}


def test_navigation_is_the_same_on_every_page(pages):
	shells = set()
	for name, page in pages.items():
		found = re.findall(r"<!-- shell: .*?<!-- /shell -->", page.source, re.S)
		assert len(found) == 1, name
		assert f'href="{name}.html" aria-current="page"' in found[0], name
		shells.add(re.sub(r' aria-current="(page|true)"', "", found[0]))
	assert len(shells) == 1


@pytest.mark.parametrize("name", PAGES)
def test_links_and_files_exist(name, pages):
	page = pages[name]
	assert len(page.ids) == len(set(page.ids)), "duplicate ids"
	missing = []
	for ref in page.refs:
		url = urlsplit(ref)
		if url.scheme or url.netloc:
			continue
		target = ROOT / unquote(url.path) if url.path else ROOT / f"{name}.html"
		if not target.is_file():
			missing.append(ref)
		elif (
			url.fragment
			and target.suffix == ".html"
			and target.stem in pages
			and url.fragment not in pages[target.stem].ids
		):
			missing.append(ref)
	assert not missing


@pytest.mark.parametrize("name", PAGES)
def test_public_anchors_stay(name, pages):
	assert set(ANCHORS[name].split()) <= set(pages[name].ids)


@pytest.mark.parametrize("name", REDIRECTS)
def test_old_pages_redirect_to_a_section_that_exists(name, pages):
	text = (ROOT / f"{name}.html").read_text(encoding="utf-8")
	targets = re.findall(r'"?((?:%s)\.html)(?:#([\w-]+))?' % "|".join(PAGES), text)
	assert targets
	assert all(not anchor or anchor in pages[file[:-5]].ids for file, anchor in targets)


@pytest.mark.parametrize("name", PAGES)
def test_every_chinese_string_has_english(name, pages):
	page = pages[name]
	known = _dictionary(page)
	# prefs.js maps a string of only full-width punctuation by itself.
	rest = {s for s in page.chinese if s not in known and CJK.search(re.sub(r"[、，。：；！？（）]", "", s))}
	assert rest - {"中文"} == set()


def test_styles_and_scripts_carry_one_version_everywhere():
	"""A page that names an older version would show returning visitors the old file from their cache."""
	seen: dict[str, dict[str, list[str]]] = {}
	for page in [*ROOT.glob("*.html"), *(ROOT / "diagrams").glob("*.html")]:
		text = page.read_text(encoding="utf-8")
		for name, version in re.findall(
			r'(?:href|src)="(?:\.\./)?(showcase/[\w./-]+\.(?:css|js))(?:\?v=(\w+))?"', text
		):
			seen.setdefault(name, {}).setdefault(version, []).append(page.name)
	assert not {n: v for n, v in seen.items() if len(v) > 1 or "" in v}
