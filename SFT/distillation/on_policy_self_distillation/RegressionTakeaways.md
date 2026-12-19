# Which answers changed after training on 1,024 prompts?

## Question and prediction

If broken formatting explains the 2M drop, most newly wrong outputs should
be missing SQL. If the problem is semantic, many will run and return wrong rows.

## Controlled settings and measured results

[Pair each greedy evaluation](diagnostics.py) with the same initial SFT
example ID. A gain means wrong to correct under the MySQL judge. A loss
means correct to wrong. Each column compares an independent run to SFT.

| Budget | 250K gains / losses | 2M gains / losses | 2M net |
|---|---:|---:|---:|
| Low | 67 / 64 | 70 / 103 | −33 |
| Medium | 62 / 53 | 63 / 71 | −8 |
| High | 57 / 34 | 65 / 59 | +6 |
| Zero, separate panel | 29 / 18 | 38 / 25 | +13 |

![Fixed prefix KL and paired changes](diagnostics.png)

## Explanation and limitations

Low accounts for 33 of the 35 net lost main-panel matches. Among its 103
losses, 63 queries ran with wrong results, 33 failed execution and seven
had no SQL. Among the 70 gains, 56 previously ran with wrong results and
14 failed execution. Formatting alone cannot explain the drop.

| SQL component changed | Low losses | Low gains |
|---|---:|---:|
| Selected expressions | 52/103 | 33/70 |
| WHERE | 47/103 | 42/70 |
| Aggregate | 32/103 | 19/70 |
| GROUP BY | 24/103 | 17/70 |
| JOIN | 5/103 | 1/70 |

Structural changes overlap and can include aliases. Parsing failed for
11 losses and two gains. Similar selected-expression rates on both sides
give little reason to target that component alone. A changed expression
does not identify the first mistaken token.

## Follow-up and open question

In the [wider run](WideTakeaways.md), the low-budget deficit shrank
from 33 to five matches. High moved from six above SFT to sixteen below.
Across the main panel, newly failing executions outweighed repaired
execution failures by 39. Grouping MySQL error messages would help
distinguish invalid identifiers from syntax problems.
