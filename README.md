<p align="center"><img src="assets/avatar.jpg" width="96" alt="Unfavorable Semicircle"></p>

# Unfavorable Semicircle

FEND 5 and MAX_TEND hide the same poem in their audio. The pulses in FEND 10 give us a scale for reading it.

```sh
just poem
```

Needs `ffmpeg`, `ffprobe`, `curl` and `cargo` (`cargo run --release -- poem` if you don't have `just`).

The first run downloads the [recordings](https://archive.org/details/unfavorable-semicircle-archive) to `~/.cache/ufsc` or `$XDG_CACHE_HOME/ufsc` and writes `poem.txt`, `poem_max_tend.txt` and `summary.json` to `out/`.

## Commands

- `just poem` — decode the core recordings (`FEND`, `MAX_TEND`, `CLEAN`, `CRIMP`, `LOCK`) or a single source (`--source fend5|max-tend|fond-right`)
- `just verify <family>` — run a family decoder or binary verifier (`clean`, `crimp`, `lock-tables`, `malform-freebird`, `dual`, `grid-messages`, `upright`, `azo-neo`, `s15-fire`, `s15-73671`, `s15-56849-vox`, `hull-ue4`, `harvest-art`, `harvest-layout`, `node-layout`, `diff`, `golden-evtx`, `golden-10586`, `rapid-step55`, `bring-period`, `slim-stream`, `sn-brother-green`, `fond-dualcon`, `locus-mirror`, `breadth-screw`, `moth-grid`, `holdout`, `all-public`, or `--ref <file>` targets: `brine-qtwebkit`, `brine-cef`, `locus-cnc3`, `locus-libcef`, `lock-left`, `loyal-duet`, `broad-silverlight`, `brill-javafx`)
- `just render <target>` — render visual/audio proofs into `out/render/` (`harvest`, `golden`, `grid-messages`, `upright`, `rgb3d`, `raster`, `sn-bars`, `audio`, `malform-freebird`)
- `just cache` — check cached vs missing sizes and download times before fetching (`just cache fetch --family <name>`)
- `just findings` — validate the append-only JSONL records in `findings/` and report runnable verifier coverage

`findings/` holds 3 append-only JSONL files plus `schema.json` (`findings.jsonl`, `series.jsonl`, `connections.jsonl`) and pre-rendered PNG proofs in `findings/gallery/`. If you use coding agents to verify or investigate further, start at [AGENTS.md](AGENTS.md) and [.agents/skills/ufsc-research/SKILL.md](.agents/skills/ufsc-research/SKILL.md).

Code is under the [MIT license](LICENSE); it does not cover the videos or anything found inside them.

## Community credits

This work builds on years of research and archiving by the Unfavorable Semicircle community at [unfavorablesemicircle.com](https://www.unfavorablesemicircle.com/). Thanks especially to N25_CT13, Ben's Fractals, jeevesthefourth, Fiddlerblue, thisiss, Divine_Chaos100, Fufeng Industries, noxxy, Piecat, ShinyQuagsire, Dom, Freezepond, Unfavorablist, lukidot, tomasf, Hamish JT, tukkek, vanjac, dan1601, hellajt, extra, NKC1982, kingrodian, and Risto. On [FEND](https://www.unfavorablesemicircle.com/FEND), Ben's Fractals spotted the sinc pulses and the link to FOND 5, N25_CT13 proposed the scale, and jeevesthefourth discovered the separate 1-second noise-clip encoding of the extended poem in HOLDOUT; see `findings/findings.jsonl` for per-finding credits.
