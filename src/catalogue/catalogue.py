"""
Catalogue: the archive's descriptive metadata as a searchable collection.

Reads every public asset in the main area from Preservica's search index (about 17
requests for the whole archive), stores one entry per asset in a separate ChromaDB
collection, and downloads an asset's PDF on demand so its full text can be added
to the main collection.

Only assets whose Preservica security tag is "public" are stored or downloaded.
"""
import datetime
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pyPreservica import ContentAPI, EntityAPI

from config import Config

logger = logging.getLogger(__name__)

COLLECTION = "catalogue"
ALLOWED_TAGS = {"public"}
# Admin area: kept out of the catalogue entirely
DEFAULT_EXCLUDE = {"871eb1fb-e562-4c68-95fa-a04228ba74d0"}

PAGE_SIZE = 1000
PAUSE = 0.25
MAX_DOWNLOAD_MB = 60
DC = ['title', 'creator', 'subject', 'description', 'publisher', 'contributor', 'date',
      'type', 'format', 'identifier', 'language', 'relation', 'coverage']
ICAEW = ['ContentType', 'QA']
SIGNED_OFF = re.compile(r'\b(NK|CM|MEP)\b')
AI_NOTE = re.compile(r'\s*\(AI generated description\)\s*$', re.I)


def portal_url(ref: str) -> str:
    return f"https://icaew.access.preservica.com/portal/asset/sdb%3AIO%7C{ref}"


# ── Reading the search index ─────────────────────────────────────────────────

def _search(content, fields, metadata):
    """Yield (document type, reference, {field: value}) for every hit, 1,000 per request."""
    query = json.dumps({"q": "*", "fields": fields,
                        "sort": [{"sortFields": ["xip.created"], "sortOrder": "asc"}]})
    start, total, seen = 0, None, set()
    while total is None or start < total:
        time.sleep(PAUSE)
        for attempt in range(3):
            response = content.session.post(
                f'{content.protocol}://{content.server}/api/content/search',
                data={'start': str(start), 'max': str(PAGE_SIZE), 'metadata': metadata, 'q': query},
                headers={'Content-Type': 'application/x-www-form-urlencoded',
                         'Preservica-Access-Token': content.token},
                timeout=120)
            if response.status_code == 401:
                content.token = content.__token__()
                continue
            if response.status_code == 200:
                break
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"Search failed at {start} (HTTP {response.status_code}): {response.text[:200]}")
        value = response.json()['value']
        total = int(value['totalHits'])
        if not value['objectIds']:
            break
        for object_id, values in zip(value['objectIds'], value['metadata']):
            doc_type, ref = object_id.split('|', 1)
            if ref not in seen:
                seen.add(ref)
                yield doc_type.split(':')[-1], ref, {v['name']: v.get('value') for v in values}
        start += len(value['objectIds'])


def _as_list(value, date=False) -> List[str]:
    if value is None:
        return []
    out = []
    for v in (value if isinstance(value, list) else [value]):
        if date and isinstance(v, (int, float)):
            v = datetime.datetime.fromtimestamp(v / 1000, datetime.timezone.utc).strftime('%Y-%m-%d')
        if v is not None and str(v).strip():
            out.append(str(v).strip())
    return out


def fetch_public_assets(content, exclude=DEFAULT_EXCLUDE) -> List[Dict[str, Any]]:
    """Every public asset outside the excluded folders, as plain dicts."""
    titles = {}
    for _, ref, m in _search(content, [{"name": "xip.document_type", "values": ["SO"]}], ['xip.title']):
        titles[ref] = (_as_list(m.get('xip.title')) or [ref])[0]
    metadata = (['xip.title', 'xip.security_descriptor', 'xip.parent_hierarchy']
                + [f'oai_dc.{f}' for f in DC] + [f'icaew.{f}' for f in ICAEW])
    assets = []
    for doc_type, ref, m in _search(content, [{"name": "xip.document_type", "values": ["IO"]}], metadata):
        if doc_type != 'IO':
            continue
        tag = (_as_list(m.get('xip.security_descriptor')) or [''])[0]
        if tag not in ALLOWED_TAGS:
            continue
        chain = ' '.join(_as_list(m.get('xip.parent_hierarchy'))).split()
        if exclude & (set(chain) | {ref}):
            continue
        ancestors = chain[1:] if chain[:1] == [ref] else chain
        folder = '/'.join(titles.get(r, r) for r in reversed(ancestors))
        a = {'ref': ref, 'tag': tag, 'title': (_as_list(m.get('xip.title')) or [''])[0],
             'folder': folder, 'area': folder.split('/')[0] if folder else ''}
        for f in DC:
            a[f'dc:{f}'] = _as_list(m.get(f'oai_dc.{f}'), date=(f == 'date'))
        for f in ICAEW:
            a[f'icaew:{f}'] = _as_list(m.get(f'icaew.{f}'))
        assets.append(a)
    return assets


# ── Catalogue entries ────────────────────────────────────────────────────────

def entry_text(a: Dict[str, Any]) -> str:
    """The text that is embedded and shown to the model for one asset."""
    lines = [f"Title: {a['title'] or (a['dc:title'] or [''])[0]}"]
    if a['dc:date']:
        lines.append(f"Date: {a['dc:date'][0]}")
    kind = ', '.join(a['icaew:ContentType'] or a['dc:type'])
    if kind:
        lines.append(f"Type: {kind}")
    if a['dc:creator']:
        lines.append(f"Creator: {'; '.join(a['dc:creator'])}")
    if a['dc:subject']:
        lines.append(f"Subjects: {'; '.join(a['dc:subject'])}")
    if a['dc:identifier']:
        lines.append(f"Identifier: {'; '.join(a['dc:identifier'])}")
    if a['folder']:
        lines.append(f"Collection: {a['folder'].replace('/', ' > ')}")
    desc = ' '.join(AI_NOTE.sub('', d) for d in a['dc:description'])
    if desc:
        lines.append(f"Description: {desc}")
    return '\n'.join(lines)


def entry_metadata(a: Dict[str, Any]) -> Dict[str, Any]:
    date = a['dc:date'][0] if a['dc:date'] else ''
    year = int(date[:4]) if date[:4].isdigit() else 0
    qa = ' '.join(a['icaew:QA'])
    description = ' '.join(a['dc:description'])
    return {
        'source': 'catalogue',
        'asset_ref': a['ref'],
        'title': a['title'] or (a['dc:title'] or [''])[0],
        'date': date,
        'year': year,
        'content_type': ', '.join(a['icaew:ContentType']),
        'area': a['area'],
        'folder': a['folder'],
        'format': ', '.join(a['dc:format']).lower(),
        'description': AI_NOTE.sub('', description),
        'ai_description': bool(AI_NOTE.search(description)),
        'checked': bool(SIGNED_OFF.search(qa)),
        'security_tag': a['tag'],
        'preservica_url': portal_url(a['ref']),
    }


class Catalogue:
    """The catalogue collection, plus on-demand PDF downloads."""

    def __init__(self, vector_store):
        self.config = Config()
        self.vector_store = vector_store  # reused for its client and embeddings
        self.collection = vector_store.client.get_or_create_collection(
            name=COLLECTION, metadata={"description": "One entry per public asset (index metadata)"})
        self._entity = None

    # Preservica connections, created when first needed
    def _credentials(self):
        c = self.config
        if not all([c.PRESERVICA_USERNAME, c.PRESERVICA_PASSWORD, c.PRESERVICA_SERVER]):
            raise RuntimeError("Preservica credentials are missing from .env")
        return dict(username=c.PRESERVICA_USERNAME, password=c.PRESERVICA_PASSWORD,
                    tenant=c.PRESERVICA_TENANT, server=c.PRESERVICA_SERVER)

    @property
    def entity(self):
        if self._entity is None:
            self._entity = EntityAPI(**self._credentials())
        return self._entity

    def count(self) -> int:
        return self.collection.count()

    # ── Building ──
    def build(self, exclude=DEFAULT_EXCLUDE) -> Dict[str, int]:
        """Read the index and bring the catalogue up to date. Entries whose text has
        not changed keep their embeddings; assets that are no longer public (or no
        longer exist) are removed."""
        content = ContentAPI(**self._credentials())
        logger.info("Reading the search index...")
        assets = fetch_public_assets(content, exclude)
        logger.info(f"{len(assets)} public assets in the main area")

        existing = {}
        got = self.collection.get(include=['documents'])
        for ref, doc in zip(got['ids'], got['documents']):
            existing[ref] = doc

        wanted = {a['ref'] for a in assets}
        stale = [ref for ref in existing if ref not in wanted]
        if stale:
            for i in range(0, len(stale), 5000):
                self.collection.delete(ids=stale[i:i + 5000])

        todo = [(a, entry_text(a)) for a in assets]
        changed = [(a, t) for a, t in todo if existing.get(a['ref']) != t]
        unchanged = [(a, t) for a, t in todo if existing.get(a['ref']) == t]

        batch = 500
        for i in range(0, len(changed), batch):
            part = changed[i:i + batch]
            texts = [t for _, t in part]
            embeddings = self.vector_store.generate_embeddings(texts)
            self.collection.upsert(ids=[a['ref'] for a, _ in part], documents=texts,
                                   embeddings=embeddings, metadatas=[entry_metadata(a) for a, _ in part])
            logger.info(f"Embedded {min(i + batch, len(changed))} of {len(changed)}")
        # Metadata only (e.g. QA sign-off) can change without the text changing
        for i in range(0, len(unchanged), 5000):
            part = unchanged[i:i + 5000]
            self.collection.update(ids=[a['ref'] for a, _ in part],
                                   metadatas=[entry_metadata(a) for a, _ in part])

        return {'assets': len(assets), 'embedded': len(changed), 'removed': len(stale),
                'total': self.collection.count()}

    # ── Searching ──
    def search(self, query: str, n_results: int = 8, where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        if not self.collection.count():
            return []
        embedding = self.vector_store.generate_embeddings([query])
        r = self.collection.query(query_embeddings=embedding, n_results=n_results, where=where or None)
        return [{'document': d, 'metadata': m, 'distance': dist, 'id': i,
                 'preservica_link': m.get('preservica_url', '')}
                for d, m, dist, i in zip(r['documents'][0], r['metadatas'][0], r['distances'][0], r['ids'][0])]

    def facets(self) -> Dict[str, Any]:
        """Content types (with counts) and the year range, for the page's filters."""
        got = self.collection.get(include=['metadatas'])
        types, years = {}, []
        for m in got['metadatas']:
            for t in filter(None, (m.get('content_type') or '').split(', ')):
                types[t] = types.get(t, 0) + 1
            if m.get('year'):
                years.append(m['year'])
        return {'content_types': sorted(types.items(), key=lambda kv: -kv[1]),
                'year_min': min(years) if years else None, 'year_max': max(years) if years else None,
                'total': len(got['ids'])}

    # ── Downloading ──
    def download_pdf(self, ref: str, folder: Path) -> Optional[Path]:
        """Download an asset's PDF to folder/<ref>.pdf. Returns None when the asset is
        not public, has no PDF, or the PDF is too large."""
        target = folder / f"{ref}.pdf"
        if target.exists() and target.stat().st_size > 0:
            return target
        asset = self.entity.asset(ref)
        if getattr(asset, 'security_tag', '') not in ALLOWED_TAGS:
            logger.warning(f"{ref} is not public in Preservica; not downloading")
            return None
        reps = list(self.entity.representations(asset))
        # Access copies first (usually smaller), then the preservation original
        reps.sort(key=lambda r: 0 if 'access' in (getattr(r, 'rep_type', '') or getattr(r, 'type', '') or '').lower() else 1)
        for rep in reps:
            for co in self.entity.content_objects(rep):
                generations = list(self.entity.generations(co))
                for gen in generations[-1:] + generations[:-1]:
                    for bs in gen.bitstreams:
                        if not bs.filename.lower().endswith('.pdf'):
                            continue
                        size_mb = (int(getattr(bs, 'length', 0) or 0)) / 1_000_000
                        if size_mb > MAX_DOWNLOAD_MB:
                            logger.warning(f"{ref}: PDF is {size_mb:.0f} MB; skipping")
                            return None
                        folder.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_suffix('.part')
                        self.entity.bitstream_content(bs, str(tmp))
                        tmp.rename(target)
                        return target
        logger.info(f"{ref}: no PDF found")
        return None
