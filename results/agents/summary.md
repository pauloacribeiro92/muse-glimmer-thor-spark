## Aider Polyglot, Python

Cache columns cover only sessions with counters. Calls and output include failed sessions. A failed agent session can leave a solution that passes the restored tests.

| Config | Passed | Total wall | Median per exercise | Calls | Cache reuse | Uncached prompt tokens | Sessions with counters | Output tokens | Failed sessions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| abl-dual-claude | 34/34 | 15.7 min | 26.6 s | 143 | 91.4% | 242,368 | 34/34 | 44,635 | 0 |
| qwen-claude | 12/19 | 40.5 min | 59.5 s | 683 | 90.4% | 169,488 | 11/19 | 135,508 | 8 |
| qwen-pi | 26/34 | 54.4 min | 51.6 s | 708 | 87.6% | 277,103 | 27/34 | 167,666 | 7 |
| stock-dual-claude | 34/34 | 15.8 min | 25.3 s | 144 | 91.5% | 240,659 | 34/34 | 44,740 | 0 |
| stock-dual-pi | 34/34 | 13.3 min | 21.8 s | 162 | 79.0% | 169,140 | 34/34 | 43,185 | 0 |
| stock-marlin-claude | 34/34 | 20.7 min | 32.1 s | 147 | 91.5% | 247,539 | 34/34 | 48,859 | 0 |

## visual-three (3 turns)

| Config | Turn times | Total | Calls | Cache reuse | Uncached prompt tokens | Output tokens | Model HTTP |
|---|---|---:|---:|---:|---:|---:|---:|
| abl-dual-claude | 70 / 88 / 88 s | 246 s | 20 | 95.2% | 26,116 | 13,711 | 239 s |
| abl-nocache-claude | 175 / 150 / 143 s | 468 s | 16 | 0.0% | 419,087 | 13,096 | 466 s |
| qwen-pi | 47 / 59 / 41 s | 147 s | 19 | 92.0% | 11,993 | 8,310 | 142 s |
| stock-dual-claude | 90 / 66 / 102 s | 258 s | 25 | 96.0% | 28,887 | 15,574 | 256 s |
| stock-dual-pi | 61 / 50 / 49 s | 160 s | 17 | 88.7% | 20,606 | 10,391 | 155 s |
| stock-marlin-claude | 77 / 79 / 93 s | 249 s | 27 | 96.6% | 25,684 | 13,067 | 248 s |

## visual-ui (3 turns)

| Config | Turn times | Total | Calls | Cache reuse | Uncached prompt tokens | Output tokens | Model HTTP |
|---|---|---:|---:|---:|---:|---:|---:|
| abl-dual-claude | 95 / 93 / 75 s | 262 s | 26 | 96.0% | 36,645 | 15,294 | 260 s |
| qwen-pi | 95 / 82 / 22 s | 199 s | 10 | 94.5% | 5,661 | 14,077 | 195 s |
| stock-dual-claude | 103 / 107 / 51 s | 261 s | 28 | 96.2% | 36,452 | 14,988 | 258 s |
| stock-dual-pi | 60 / 68 / 46 s | 173 s | 15 | 87.7% | 25,450 | 11,779 | 168 s |
| stock-marlin-claude | 91 / 90 / 44 s | 225 s | 19 | 95.7% | 24,180 | 12,028 | 223 s |

## boxoffice (3 turns)

| Config | Turn times | Total | Calls | Cache reuse | Uncached prompt tokens | Output tokens | Model HTTP |
|---|---|---:|---:|---:|---:|---:|---:|
| abl-dual-claude | 40 / 45 / 47 s | 132 s | 14 | 94.2% | 19,728 | 8,102 | 127 s |
| abl-nocache-claude | 110 / 139 / 152 s | 401 s | 20 | 0.0% | 495,648 | 8,349 | 397 s |
| stock-dual-claude | 37 / 51 / 60 s | 148 s | 28 | 96.9% | 22,805 | 9,351 | 144 s |
| stock-dual-pi | 24 / 55 / 70 s | 149 s | 23 | 92.0% | 21,354 | 11,306 | 141 s |
| stock-marlin-claude | 63 / 54 / 70 s | 187 s | 32 | 97.2% | 23,804 | 10,423 | 183 s |
