"""Vime's Rime engine as a JSON-lines server, for the local Vime Chinese simulator.

Runs under Linux (WSL) next to libvimerime.so, built from the Vime repo's
Dependencies/VimeRime by build_vimerime.sh, with Vime's compiled RimeData.bundle as shared
data. It mirrors Shared/Chinese/RimeEngine.swift for plain pinyin: schema vime_pinyin,
simplification on, traditionalization off, 60 candidates per snapshot, completions longer than
the syllables typed plus two dropped (RimeEngine.completionFits). The user directory is a fresh
temporary folder and nothing is ever committed, so nothing is learned between queries.

    python3 rime_server.py LIBVIMERIME RIMEDATA_DIR [USERDB_TEXT]

USERDB_TEXT, a Rime user dictionary export ("phrase<TAB>syllables<TAB>commits" lines), is merged
into the fresh user dictionary before the engine starts, as ChineseLearnedWords.applyPending does
for learned words and cell dictionaries.

One JSON request per stdin line, one JSON reply per stdout line:
    {"op": "type", "keys": "nihao"}    snapshots after each key, typed one by one from empty
    {"op": "lookup", "spelling": "...", "limit": 4}   candidates of a spelling (lookup session)
    {"op": "lookups", "spellings": [...], "limit": 8}  {"results": [lookup reply, ...]}
    {"op": "readings"}                 "character<TAB>syllable[<TAB>weight]" lines of vime_pinyin.table.bin
    {"op": "quit"}
A candidate is {text, comment, genuine, covers, user, sentence, quality, completion}.
"""
import ctypes as C
import json
import os
import sys
import tempfile

LIMIT = 60


class Candidate(C.Structure):
    _fields_ = [('text', C.c_char_p), ('comment', C.c_char_p), ('completion', C.c_bool),
                ('genuine', C.c_char_p), ('coversInput', C.c_bool), ('userPhrase', C.c_bool),
                ('sentence', C.c_bool), ('quality', C.c_double)]


class Snapshot(C.Structure):
    _fields_ = [('input', C.c_char_p), ('preedit', C.c_char_p), ('cursor', C.c_int32),
                ('selectionStart', C.c_int32), ('selectionEnd', C.c_int32), ('commit', C.c_char_p),
                ('candidates', C.POINTER(Candidate)), ('candidateCount', C.c_int32),
                ('highlighted', C.c_int32), ('pageSize', C.c_int32), ('commitWord', C.c_char_p),
                ('commitCode', C.c_char_p)]


def s(p):
    return p.decode('utf-8') if p is not None else None


def syllable_count(preedit):
    parts = preedit.replace("'", ' ').split(' ')
    return sum(1 for p in parts if any('a' <= ch.lower() <= 'z' for ch in p))


def completion_fits(text, syllables):
    if syllables <= 0:
        return True
    hanzi = sum(1 for ch in text if is_ideographic(ch))
    return hanzi <= syllables + 2


def is_ideographic(ch):
    o = ord(ch)
    return (0x3006 <= o <= 0x3007 or 0x3021 <= o <= 0x3029 or 0x3038 <= o <= 0x303A or 0x3400 <= o <= 0x4DBF
            or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3FFFF)


def main():
    lib = C.CDLL(sys.argv[1])
    lib.vime_rime_start.argtypes = [C.c_char_p, C.c_char_p]
    lib.vime_rime_start.restype = C.c_bool
    lib.vime_rime_create_session.restype = C.c_size_t
    lib.vime_rime_select_schema.argtypes = [C.c_size_t, C.c_char_p]
    lib.vime_rime_select_schema.restype = C.c_bool
    lib.vime_rime_set_option.argtypes = [C.c_size_t, C.c_char_p, C.c_bool]
    lib.vime_rime_process_key.argtypes = [C.c_size_t, C.c_int32, C.c_int32]
    lib.vime_rime_process_key.restype = C.c_bool
    lib.vime_rime_set_input.argtypes = [C.c_size_t, C.c_char_p]
    lib.vime_rime_set_input.restype = C.c_bool
    lib.vime_rime_clear.argtypes = [C.c_size_t]
    lib.vime_rime_snapshot.argtypes = [C.c_size_t, C.c_int32]
    lib.vime_rime_snapshot.restype = Snapshot
    lib.vime_rime_snapshot_free.argtypes = [C.POINTER(Snapshot)]
    lib.vime_rime_character_readings.argtypes = [C.c_char_p]
    lib.vime_rime_character_readings.restype = C.c_void_p
    lib.vime_rime_string_free.argtypes = [C.c_void_p]
    lib.vime_rime_userdb_import.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p]
    lib.vime_rime_userdb_import.restype = C.c_int32
    user = tempfile.mkdtemp(prefix='vime-rime-user-')
    if len(sys.argv) > 3:
        n = lib.vime_rime_userdb_import(os.path.join(user, 'vime_pinyin.userdb').encode(), b'vime_pinyin',
                                        sys.argv[3].encode())
        if n < 0:
            raise SystemExit('vime_rime_userdb_import failed')
        print(f'imported {n} userdb lines', file=sys.stderr, flush=True)
    if not lib.vime_rime_start(sys.argv[2].encode(), user.encode()):
        raise SystemExit('vime_rime_start failed')

    def session():
        sid = lib.vime_rime_create_session()
        if not lib.vime_rime_select_schema(sid, b'vime_pinyin'):
            raise SystemExit('no vime_pinyin schema')
        lib.vime_rime_set_option(sid, b'traditionalization', False)
        lib.vime_rime_set_option(sid, b'simplification', True)
        return sid

    typing, lookup = session(), session()

    def snapshot(sid, limit=LIMIT):
        raw = lib.vime_rime_snapshot(sid, limit)
        try:
            preedit = s(raw.preedit) or ''
            syl = syllable_count(preedit)
            out = []
            for i in range(raw.candidateCount):
                c = raw.candidates[i]
                text = s(c.text) or ''
                if c.completion and not completion_fits(text, syl):
                    continue
                out.append({'text': text, 'comment': s(c.comment), 'genuine': s(c.genuine) or text,
                            'covers': bool(c.coversInput), 'user': bool(c.userPhrase),
                            'sentence': bool(c.sentence), 'quality': c.quality, 'completion': bool(c.completion)})
            return {'input': s(raw.input) or '', 'preedit': preedit, 'candidates': out}
        finally:
            lib.vime_rime_snapshot_free(C.byref(raw))

    for line in sys.stdin:
        req = json.loads(line)
        op = req['op']
        if op == 'quit':
            break
        if op == 'type':
            lib.vime_rime_clear(typing)
            states = []
            for ch in req['keys']:
                lib.vime_rime_process_key(typing, ord(ch), 0)
                states.append(snapshot(typing))
            lib.vime_rime_clear(typing)
            reply = {'states': states}
        elif op == 'lookup':
            lib.vime_rime_set_input(lookup, req['spelling'].encode())
            reply = snapshot(lookup, req.get('limit', LIMIT))
        elif op == 'lookups':
            results = []
            for spelling in req['spellings']:
                lib.vime_rime_set_input(lookup, spelling.encode())
                results.append(snapshot(lookup, req.get('limit', LIMIT)))
            reply = {'results': results}
        elif op == 'readings':
            raw = lib.vime_rime_character_readings(os.path.join(sys.argv[2], 'vime_pinyin.table.bin').encode())
            if not raw:
                reply = {'error': 'readings'}
            else:
                reply = {'lines': C.string_at(raw).decode('utf-8')}
                lib.vime_rime_string_free(raw)
        else:
            reply = {'error': op}
        sys.stdout.write(json.dumps(reply, ensure_ascii=False) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
