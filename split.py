"""Song-level 80:10:10 partition for the organized_mp3_200 collection.

--root uses file and directory names only. Its provisional partition is for
planning, never for training. --zip uses the sealed archive and recomputes
the partition by connected work components. No audio is decoded or extracted.
Outputs are immutable. A rerun with identical input may reuse identical files.
"""
import argparse
import collections
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

ROOT = "organized_mp3_200"
PARTITIONS = ("train", "val", "test")
RATIOS = (8, 1, 1)
SATB = {"Soprano", "Alto", "Tenor", "Bass"}
SEED = "pawchorale-work-v1-20261217"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def directory_names(root):
    # Never open dataless placeholders on a machine still downloading the collection.
    with os.scandir(root) as top:
        for entry in top:
            if entry.is_dir(follow_symlinks=False) and entry.name.isdecimal():
                with os.scandir(entry.path) as files:
                    for f in files:
                        require(not f.is_symlink(), "symlink " + f.name)
                        yield f"{ROOT}/{entry.name}/{f.name}"


def index(names, expected):
    songs = collections.defaultdict(set)
    for name in names:
        bits = PurePosixPath(name).parts
        if len(bits) == 3 and bits[0] == ROOT and bits[1].isdecimal():
            songs[bits[1]].add(bits[2])
    require(len(songs) == expected, f"expected {expected} songs, got {len(songs)}")
    rows = {}
    for sid in sorted(songs, key=int):
        files = songs[sid]
        prefix = f"{ROOT}/{sid}/"
        masters = sorted(x for x in files if x.lower().endswith("_master.mp3"))
        require(masters == [f"{sid}_master.mp3"], "master error " + sid)
        require({"manifest.json", "manifest.csv", "choral_mixture.midi", "choral_music_score.xml"} <= files,
                "missing annotation " + sid)
        mp3s = sorted(f for f in files if f.lower().endswith(".mp3") and f not in masters)
        require(all(f.startswith(sid + "_") for f in mp3s), "bad stem name " + sid)
        stems = [f[len(sid) + 1:-4] for f in mp3s]
        singers = [s for s in stems if s.casefold() != "accomp"]
        require(len(singers) > 0, "no vocal stems " + sid)
        n = len(singers)
        shape = "SATB" if n == 4 and set(singers) == SATB else f"{n}part"
        midis = sum(f.lower().endswith(".mid") for f in files)
        rows[sid] = {
            "song_id": sid, "source": "modern" if "song_info.json" in files else "legacy",
            "parts": n, "layout": shape, "master": prefix + masters[0],
            "manifest": prefix + "manifest.json", "mixture_midi": prefix + "choral_mixture.midi",
            "voice_stems": "|".join(singers), "part_midis": midis,
            "accompaniment": int(len(singers) != len(stems)),
            "review_part_map": int(midis != len(stems)),
        }
    return rows


def make_groups(rows, edges):
    parent = {i: i for i in rows}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, reason in edges:
        x, y = sorted((root(a), root(b)), key=int)
        parent[y] = x
    groups = collections.defaultdict(list)
    for sid in sorted(rows, key=int):
        groups["work_" + root(sid)].append(sid)
    return groups


def partition(rows, groups, seed):
    # Integer song budgets. Never cut a component to make exact quotas.
    stops = (len(rows) * 8 // 10, len(rows) * 9 // 10)
    budgets = (stops[0], stops[1] - stops[0], len(rows) - stops[1])
    def features(r):
        yield "all"
        yield r["source"]
        yield r["layout"]
        yield r["source"] + "-" + r["layout"]
        if r["review_part_map"]:
            yield "review"
        if r["accompaniment"]:
            yield "accomp"
    counts = {g: collections.Counter(k for sid in ids for k in features(rows[sid]))
              for g, ids in groups.items()}
    sizes = collections.Counter(k for r in rows.values() for k in features(r))
    assigned = [collections.Counter() for _ in PARTITIONS]
    def tie(group, suffix):
        return digest((seed + ":" + group + ":" + suffix).encode())
    def priority(g):
        return (-len(groups[g]), min(sizes[k] for k in counts[g]), tie(g, "order"))
    for group in sorted(groups, key=priority):
        inc = counts[group]
        def cost(i):
            overflow = max(0, assigned[i]["all"] + inc["all"] - budgets[i])
            diff = 0.0
            for key, n in sorted(inc.items()):
                target = sizes[key] * RATIOS[i] / 10
                margin = 2 * n * (assigned[i][key] - target) + n * n
                diff += (6 if key in ("legacy", "modern") else 1) * margin / max(1.0, target)
            return overflow, round(diff, 10), tie(group, str(i))
        i = min(range(3), key=cost)
        assigned[i].update(inc)
        for sid in groups[group]:
            rows[sid].update(split=PARTITIONS[i], group_id=group)
    require(all(c["all"] for c in assigned), "infeasible partition with nonempty folds")
    return {s: dict(assigned[i]) for i, s in enumerate(PARTITIONS)}


def csv_bytes(rows, columns):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def publish(out, rows, seed, final, edges=(), extra=None, meta=None, hits=()):
    groups = make_groups(rows, edges)
    usable = {}
    for group, ids in groups.items():
        if set(ids).intersection(hits):
            for sid in ids:
                rows[sid].update(split="excluded", group_id=group)
        else:
            usable[group] = ids
    active = {sid: rows[sid] for ids in usable.values() for sid in ids}
    require(len(usable) >= 3, "need at least three independent work groups")
    stats = partition(active, usable, seed)
    require(all(rows[a]["split"] == rows[b]["split"] for a, b, _ in edges), "group leakage")
    fields = ["song_id", "split", "group_id", "source", "parts", "layout", "master",
              "manifest", "mixture_midi", "voice_stems", "part_midis", "accompaniment", "review_part_map"]
    documents = {"splits.csv": csv_bytes(rows.values(), fields)}
    ids = {s: [i for i, r in rows.items() if r["split"] == s] for s in PARTITIONS}
    for s, values in ids.items():
        documents[s + ".txt"] = ("\n".join(values) + "\n").encode()
    excluded = [sid for sid, row in rows.items() if row["split"] == "excluded"]
    if final:
        documents["excluded.txt"] = "".join(i + "\n" for i in excluded).encode()
        for sid, item in meta.items():
            item.update(split=rows[sid]["split"], group_id=rows[sid]["group_id"])
        documents["works.csv"] = csv_bytes(meta.values(), ["song_id", "split", "group_id",
            "title_key", "composer_key", "source_id", "midi_hash", "onsets", "external_hit"])
        documents["links.csv"] = csv_bytes(
            [dict(a=a, b=b, evidence=k) for a, b, k in edges], ["a", "b", "evidence"])
    summary = {
        "stage": "final" if final else "provisional", "seed": seed, "songs": len(rows),
        "folds": {k: len(v) for k, v in ids.items()}, "by_fold": stats,
        "work_groups": len(groups), "linked_groups": sum(len(v) > 1 for v in groups.values()),
        "largest_group": max(map(len, groups.values())),
        "splits_sha256": digest(documents["splits.csv"]), "external_set": "YouChorale excluded",
        "part_map_review_ids": [sid for sid, r in rows.items() if r["review_part_map"]],
        "cautions": [
            "Track IDs and nominal stem names do not guarantee unique works or validated audio alignment.",
            "Exclude Accomp from vocal labels. Inspect extra MIDIs and resolve aliases before training.",
            "Composer overlap can remain. Inspect cross-corpus title aliases and unrecognized arrangements.",
        ],
    }
    if final:
        summary["excluded_songs"] = len(excluded)
    else:
        summary["cautions"][-1] = "Check external repertoire overlap separately. No YouChorale files used to select the split."
        summary["cautions"].insert(0, "Layout-only draft. Use --zip before any fit or evaluation.")
    summary.update(extra or {})
    documents["summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    for filename, payload in documents.items():
        p = out / filename
        require(not p.is_symlink() and (not p.exists() or p.read_bytes() == payload),
                "refusing to overwrite different output: " + str(p))
    for filename, payload in documents.items():
        p = out / filename
        if not p.exists():
            with p.open("xb") as f:
                f.write(payload)
    return summary

def words(s):
    if not isinstance(s, str):
        return []
    s = unicodedata.normalize("NFKD", s.casefold()).replace("æ", "ae").replace("œ", "oe")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", s, re.UNICODE)


def title_key(value):
    value = "".join(words(value))
    return "" if value in {"", "unknown", "untitled", "title", "score", "none", "na"} else value


def external_match(titles, external):
    # The external labels include shortened incipits (e.g. "when david").
    # Err on the side of excluding related works of different authorship.
    return bool(titles & external) or any(
        (a.startswith(b) or b.startswith(a)) and min(len(a), len(b)) >= 8
        for a in titles for b in external
    )


def composer_key(value):
    names = [w for w in words(value) if not w.isdecimal()]
    value = "".join(sorted(names))
    return "" if value in {"", "unknown", "anon", "anonymous", "composer", "na"} else value


def source_key(value):
    return "".join(words(value))


def xml_authorship(data):
    """Read the MusicXML header only. No external entities or resources."""
    require(b"<!ENTITY" not in data, "entity declarations in MusicXML")
    result = {}
    for _, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("part-list", "part"):
            break
        if tag == "creator" and el.attrib.get("type") == "composer":
            result["composer"] = composer_key(el.text)
        if tag in ("work-title", "movement-title"):
            result[tag] = title_key(el.text)
    return result


def midi_signature(data):
    """Hash chord-onset sequences, ignoring texture ordering, tempo, key and note-off jitter."""
    require(data[:4] == b"MThd" and len(data) >= 14, "bad MIDI header")
    hlen, form, tracks, ticks = struct.unpack_from(">IHHH", data, 4)
    require(hlen >= 6 and form in (0, 1) and 0 < ticks < 0x8000, "unsupported MIDI format")
    i = 8 + hlen
    chords = collections.defaultdict(set)

    def vlq():
        nonlocal i
        value = 0
        for _ in range(4):
            require(i < limit, "truncated MIDI variable-length integer")
            c = data[i]
            i += 1
            value = (value << 7) | (c & 127)
            if c < 128:
                return value
        raise ValueError("oversize MIDI variable-length integer")

    for _ in range(tracks):
        require(data[i:i+4] == b"MTrk", "missing MIDI track")
        limit = i + 8 + struct.unpack_from(">I", data, i + 4)[0]
        require(limit <= len(data), "truncated MIDI track")
        i += 8
        pos, status = 0, None
        while i < limit:
            pos += vlq()
            require(i < limit, "missing MIDI event")
            if data[i] >= 128:
                status = data[i]
                i += 1
            require(status is not None, "missing running status")
            if status in (0xff, 0xf0, 0xf7):
                if status == 0xff:
                    i += 1
                length = vlq()
                i += length
                status = None
            else:
                require(0x80 <= status < 0xf0, "unsupported MIDI message")
                count = 1 if (status >> 4) in (12, 13) else 2
                require(i + count <= limit, "truncated MIDI event")
                if status >> 4 == 9 and data[i + 1] > 0:
                    chords[round(pos * 96 / ticks)].add(data[i])
                i += count
            require(i <= limit, "MIDI event beyond track end")
    require(chords, "MIDI has no note-on events")
    seq = [sorted(chords[t]) for t in sorted(chords)]

    def key(window):
        ref = window[0][0]
        return b"\xff".join(bytes(p - ref + 127 for p in chord) for chord in window)
    # At least nine joint onsets per shingle. Minor differences can still match.
    shingles = {hashlib.blake2b(key(seq[j:j+9]), digest_size=12).digest()
                for j in range(len(seq) - 8)}
    return digest(key(seq)), shingles, len(seq)


def external_keys(path):
    if not path:
        return set(), set(), None
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    require("title" in (reader.fieldnames or []), "external CSV needs header title")
    titles, sources = set(), set()
    for row in reader:
        key = title_key(row["title"])
        sid = source_key(row.get("source_id"))
        if key:
            titles.add(key)
        if sid:
            sources.add(sid)
    require(titles or sources, "no usable external references")
    return titles, sources, digest(raw)


def identify(z, rows, external_csv):
    ext_titles, ext_sources, ext_hash = external_keys(external_csv)
    meta, seen, features, edges, hits = {}, {}, {}, [], set()
    rare = collections.defaultdict(list)
    titles = collections.defaultdict(list)
    for sid, row in rows.items():
        base = f"{ROOT}/{sid}/"

        def read(name):
            info = z.getinfo(base + name)
            require(0 < info.file_size <= 32 * 1024**2, "invalid metadata size " + info.filename)
            return z.read(info)

        def link(kind, key):
            if not key:
                return
            existing = seen.setdefault((kind, key), sid)
            if existing != sid:
                edges.append((existing, sid, kind))
        j = json.loads(read("manifest.json"))
        song = json.loads(read("song_info.json")) if row["source"] == "modern" else {}
        xml = read("choral_music_score.xml")
        labels = xml_authorship(xml)
        title = (title_key(j.get("title")) or title_key(song.get("title"))
                 or labels.get("work-title") or labels.get("movement-title") or "")
        composer = (composer_key(j.get("composer")) or composer_key(song.get("composer"))
                    or labels.get("composer") or "")
        title_set = {title, title_key(j.get("title")), title_key(song.get("title")),
                     labels.get("work-title"), labels.get("movement-title")} - {"", None}
        source = str(j.get("source_id") or song.get("source_id") or "")
        aliases = song.get("source_aliases") or []
        if isinstance(aliases, str):
            aliases = [aliases]
        srcs = {source_key(x) for x in [source, *aliases]} - {""}
        if row["source"] == "legacy" and not title:
            fallback = title_key(PurePosixPath(j.get("source_file") or "").stem)
            if fallback:
                title_set.add(fallback)
        if external_match(title_set, ext_titles) or ext_sources & srcs:
            hits.add(sid)
        for src in sorted(srcs):
            link("source_id", src)
        for t in sorted(title_set):
            if composer:
                link("title_composer", (t, composer))
            titles[t].append((sid, composer))
        for doc in (j, song):
            for field in ("source_sha256", "canonical_musicxml_sha256"):
                value = doc.get(field)
                if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value):
                    link(field, value.lower())
        if row["source"] == "legacy":
            name = PurePosixPath(j.get("source_file") or "").stem
            if title_key(name) not in ("sourceoriginal", "source", "original"):
                link("legacy_filename", title_key(name))
        link("score_bytes", digest(xml))
        master = z.getinfo(row["master"])
        require(master.file_size > 0, "empty master " + sid)
        # CRC+size is a conservative co-grouping signal only, never integrity proof.
        link("master_size_crc", (master.file_size, master.CRC))
        try:
            sig, shingles, onsets = midi_signature(read("choral_mixture.midi"))
        except (ValueError, struct.error) as err:
            raise ValueError(f"cannot fingerprint song {sid}: {err}") from err
        link("chord_sequence", sig)
        if len(shingles) >= 20:
            features[sid] = shingles
            for h in shingles:
                rare[h].append(sid)
        meta[sid] = dict(song_id=sid, title_key=title, composer_key=composer, source_id=source,
                         midi_hash=sig, onsets=onsets, external_hit=int(sid in hits))
    # A missing composer can mask an edition of an existing work.
    for title, values in sorted(titles.items()):
        if len(values) > 1 and any(not author for _, author in values):
            for other, _ in values[1:]:
                edges.append((values[0][0], other, "title_missing_composer"))
    candidates = collections.Counter()
    for ids in rare.values():
        if 2 <= len(ids) <= 32:
            candidates.update(itertools.combinations(ids, 2))
    for (a, b), matches in sorted(candidates.items()):
        if matches < 10:
            continue
        x, y = features[a], features[b]
        shared = len(x & y)
        if shared >= 20 and shared / min(len(x), len(y)) >= .80:
            edges.append((a, b, "near_chord_sequence"))
    extra = {
        "external_csv_sha256": ext_hash, "external_title_keys": len(ext_titles),
        "external_source_keys": len(ext_sources), "direct_external_hit_count": len(hits),
        "missing_title_count": sum(not v["title_key"] for v in meta.values()),
        "missing_composer_count": sum(not v["composer_key"] for v in meta.values()),
        "group_rule": "connected components of source, title/composer, score, master size/CRC, transposition-invariant MIDI chord sequence or substantial 9-onset shingle overlap",
        "near_match_rule": ">=10 shared infrequent shingles, >=20 total and >=80% containment",
        "external_rule": "match on normalized title, incipit >=8 characters, or source_id, exclude entire linked work"
                         if ext_hash else "not checked; do not claim absence of external overlap",
    }
    return sorted(set(edges)), meta, hits, extra


def finalize(path, out, seed, expected, external_csv=None):
    require(path.suffix.lower() == ".zip", "use sealed .zip only")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate ZIP member")
        rows = index(names, expected)
        edges, meta, hits, extra = identify(z, rows, external_csv)
    return publish(out, rows, seed, True, edges, extra, meta, hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", type=Path)
    src.add_argument("--zip", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--expected", type=int, default=1000)
    parser.add_argument("--external-csv", type=Path,
                        help="YouChorale repertoire with title, optionally source_id. No audio or scores needed.")
    args = parser.parse_args()
    if args.root and args.external_csv:
        parser.error("external filtering belongs to the final ZIP stage")
    if args.root:
        result = publish(args.out, index(directory_names(args.root), args.expected), args.seed, False)
    else:
        result = finalize(args.zip, args.out, args.seed, args.expected, args.external_csv)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

