# Target Variable Definition

## Candidate Construct

The proposal currently frames the project as social isolation risk detection. The available
target items identified in DS1 are the three UCLA loneliness scale items:

| Variable | Codebook Meaning | Coding |
|---|---|---|
| `COMPANION2` | Lack companionship | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |
| `LEFTOUT2` | Feel left out | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |
| `ISOLATED2` | Feel isolated from others | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |

Negative values are ICPSR missing-value codes and are treated as missing.

## Proposed Working Target

`ucla_loneliness_score = COMPANION2 + LEFTOUT2 + ISOLATED2`

Range among complete cases: 0 to 9.

Binary working label:

- `loneliness_risk_ge4 = 1` if score >= 4.
- `loneliness_risk_ge4 = 0` if score < 4.

## Counts After DS1/DS14 Merge

DS14 links 727 unique sleep participants to DS1. Of these, 604 have complete
responses for all three UCLA loneliness items.

### Score Distribution

| UCLA Three-Item Score | Participants |
|---:|---:|
| 0 | 118 |
| 1 | 58 |
| 2 | 56 |
| 3 | 116 |
| 4 | 75 |
| 5 | 58 |
| 6 | 78 |
| 7 | 28 |
| 8 | 12 |
| 9 | 5 |

### Binary Label Distribution

| Label | Participants |
|---|---:|
| Low risk (<4) | 348 |
| High risk (>=4) | 256 |

## Examiner Note

This is best described as a loneliness-risk target unless the dissertation constructs an
additional social isolation index using structural social network variables. The title and
claims should avoid implying that subjective loneliness and objective social isolation are
identical constructs.
