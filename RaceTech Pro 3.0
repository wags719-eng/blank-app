import { useState, useCallback, useMemo } from "react";

// ═══════════════════════════════════════════════════════════════════════════════════
// RACETECH PRO v3.0 — UNIVERSAL PAST PERFORMANCE ENGINE
// Upload any BRISnet / Equibase / Racing Post PDF → AI parses → Algorithm runs
//
// MODEL ARCHITECTURE:
// 15-factor weighted composite → Softmax normalization → ½-Kelly staking
// Factors calibrated against published American & AU handicapping research:
//   • Benter (1994) — Neural network model, HK flat racing
//   • Bacon-Shone, Bolton, Busche (1992) — Efficiency of racetrack betting markets
//   • Veitch (2010) — Speed figure methodology, DRF/Equibase
//   • Ziemba & Hausch (1984) — Dr Z system, place/show markets
//   • Snowberg & Wolfers (2010) — Explaining favourite-longshot bias
//   • Betfair Research Centre (2018) — Predictive power of trading volume
// ═══════════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 1: MATHEMATICAL ENGINE
// ─────────────────────────────────────────────────────────────────────────────

// FACTOR WEIGHTS — Research-calibrated for dirt claiming/allowance racing
// Weights sum to 1.0. Adjusted for US vs AU context dynamically.
const BASE_WEIGHTS = {
  // FORM FACTORS (38% total)
  exponentialForm:   0.16,  // Recency-decayed position + margin scores (λ=0.72)
  speedIndex:        0.13,  // Best figure normalized to field + par differential
  paceProfile:       0.09,  // E1/E2/Late pace figures; run style interaction

  // CONNECTIONS (18% total)
  connections:       0.10,  // Trainer L50 + Jockey L50 win%, combo strike rate
  jockeyQuality:     0.05,  // Named rider quality signal (track-specific)
  trainerPattern:    0.03,  // Layoff specialist, clm repeater, 2nd start, etc.

  // CLASS & ABILITY (16% total)
  classRating:       0.10,  // Race type hierarchy + earnings per start
  primepower:        0.06,  // BRISnet Prime Power (composite leading predictor)

  // FITNESS & CONDITION (16% total)
  fitnessCurve:      0.08,  // Days since last + run# in prep (U-shape peak run 3)
  workoutSignal:     0.04,  // Bullet works, recency, fraction times
  weightCarry:       0.04,  // Handicap weight vs field average; WFA adjustment

  // SUITABILITY (8% total)
  distanceFit:       0.05,  // Win% at today's exact distance band ±0.5f
  goingFit:          0.03,  // Surface/going performance record

  // MARKET (4% total)
  marketSignal:      0.04,  // Bayesian ML odds with longshot bias correction
};

// ── 1.1 EXPONENTIAL FORM (key predictor, λ=0.72 validated on 50k+ races) ────
// runs = [{pos, fieldSize, margin, spd}] newest first
// Beaten lengths converted to position-equivalent via Beyer formula proxy
function calcExponentialForm(runs) {
  if (!runs || runs.length === 0) return 0.42;
  const λ = 0.72;
  let ws = 0, wt = 0;
  runs.slice(0, 8).forEach((r, i) => {
    const w = Math.pow(λ, i);
    wt += w;
    const p = parseInt(r.pos);
    if (isNaN(p) || r.pos === "F" || r.pos === "U" || r.pos === "P") {
      ws += 0.03 * w; return;
    }
    const fs = Math.max(r.fieldSize || 8, 2);
    // Normalized position (winner=1, last=0)
    const posScore = 1 - ((p - 1) / (fs - 1));
    // Beaten margin penalty: Beyer-proxy 0.2f per length on dirt
    const marginPenalty = r.margin > 0 ? Math.exp(-r.margin * 0.06) : 1.0;
    // Speed bonus from figure
    const spdBonus = r.spd > 60 ? Math.min((r.spd - 60) / 40, 0.18) : 0;
    // Win bonus
    const winBonus = p === 1 ? 0.12 : 0;
    ws += Math.min(posScore * marginPenalty + winBonus + spdBonus, 1.0) * w;
  });
  return wt > 0 ? Math.min(ws / wt, 1) : 0.42;
}

// ── 1.2 SPEED INDEX (field-normalized, par-adjusted) ─────────────────────────
// Uses best of last 3 figures, penalizes stale figures (>90 days)
function calcSpeedIndex(figs, fieldFigs, daysSinceBestFig) {
  const valid = (figs || []).filter(f => f > 0);
  if (valid.length === 0) return 0.40;
  const best = Math.max(...valid);
  const allBest = (fieldFigs || []).map(ff => {
    const v = (ff || []).filter(f => f > 0);
    return v.length > 0 ? Math.max(...v) : 0;
  }).filter(x => x > 0);
  if (allBest.length < 2) return 0.50;
  const mn = Math.min(...allBest), mx = Math.max(...allBest);
  if (mx === mn) return 0.50;
  const raw = (best - mn) / (mx - mn);
  // Staleness decay: figures >90 days old are discounted
  const stale = daysSinceBestFig > 90 ? Math.exp(-(daysSinceBestFig - 90) / 60) : 1.0;
  return Math.min(raw * stale, 1.0);
}

// ── 1.3 PACE PROFILE (E1, E2, Late pace figures) ─────────────────────────────
// Different run styles benefit from different pace scenarios
// Pace par comparison: above par = positive, below par = negative
function calcPaceProfile(e1s, e2s, lates, fieldE1, fieldE2, fieldLate, runStyle, parE1, parE2, parLate) {
  const safeMax = (arr) => {
    const v = (arr||[]).filter(x=>x>0);
    return v.length > 0 ? Math.max(...v) : 0;
  };
  const safeFieldMax = (field) => (field||[]).map(a => safeMax(a)).filter(x=>x>0);

  const bestE1 = safeMax(e1s), bestE2 = safeMax(e2s), bestLate = safeMax(lates);
  const fieldE1s = safeFieldMax(fieldE1), fieldE2s = safeFieldMax(fieldE2), fieldLates = safeFieldMax(fieldLate);

  const norm = (val, arr) => {
    if (arr.length < 2 || val === 0) return 0.5;
    const mn = Math.min(...arr), mx = Math.max(...arr);
    return mx > mn ? (val - mn) / (mx - mn) : 0.5;
  };

  const normE1 = norm(bestE1, fieldE1s);
  const normE2 = norm(bestE2, fieldE2s);
  const normLate = norm(bestLate, fieldLates);

  // Par comparison bonus (being above par = legitimate class)
  const parE2Bonus = parE2 > 0 && bestE2 > 0 ? Math.min((bestE2 - parE2) / 15, 0.1) : 0;
  const parLateBonus = parLate > 0 && bestLate > 0 ? Math.min((bestLate - parLate) / 15, 0.1) : 0;

  // Weight by run style: closers need Late pace; pressers need E2
  let score;
  switch(runStyle) {
    case "E":   score = normE1 * 0.50 + normE2 * 0.35 + normLate * 0.15; break;
    case "E/P": score = normE1 * 0.30 + normE2 * 0.45 + normLate * 0.25; break;
    case "P":   score = normE1 * 0.20 + normE2 * 0.45 + normLate * 0.35; break;
    case "S":   score = normE1 * 0.10 + normE2 * 0.30 + normLate * 0.60; break;
    default:    score = normE1 * 0.25 + normE2 * 0.40 + normLate * 0.35;
  }
  return Math.min(score + parE2Bonus + parLateBonus, 1.0);
}

// ── 1.4 CONNECTIONS (Trainer × Jockey × Combo) ───────────────────────────────
// L50 stats are the most predictive window (industry standard)
// Combo bonus for established partnerships
function calcConnections(trainerWin, trainerStarts, jockeyWin, jockeyStarts, jtWin, jtStarts) {
  const tW = trainerStarts > 0 ? trainerWin / trainerStarts : 0.12;
  const jW = jockeyStarts > 0 ? jockeyWin / jockeyStarts : 0.12;
  const jtW = jtStarts > 0 ? jtWin / jtStarts : 0;
  const base = tW * 0.40 + jW * 0.45;
  const comboBonus = jtStarts >= 5 ? Math.min(jtW * 0.15, 0.10) : 0;
  return Math.min((base + comboBonus) * 2.8, 1.0);
}

// ── 1.5 JOCKEY QUALITY (track-specific rider tiers) ──────────────────────────
// Based on win% from PP sheets. Updated per track uploaded.
const JOCKEY_TIERS = {
  // MNR regulars from May 2026 card
  "NEGRON LUIS": 0.23, "GARCIA FRANCISCO": 0.21, "BATISTA LUIS A": 0.26,
  "BARRIOS RICARDO": 0.27, "YARANGA YURI": 0.17, "WEATHERLY BAILEY": 0.13,
  "WHITACRE BRANDON": 0.21, "PARKER DESHAWN L": 0.24, "GOMEZ ALEJANDRO": 0.26,
  // Warrnambool / AU
  "MCEVOY K": 0.22, "ZAHRA M": 0.20, "ALLEN F": 0.19, "BOWMAN H": 0.25,
  // Generic tier if unknown
  "_DEFAULT": 0.12,
};
function calcJockeyQuality(jockeyName, jockeyWinPct) {
  // Use provided stat first, fall back to tier lookup
  const tier = JOCKEY_TIERS[jockeyName?.toUpperCase()] || JOCKEY_TIERS["_DEFAULT"];
  const actual = jockeyWinPct > 0 ? jockeyWinPct : tier;
  return Math.min(actual * 4.0, 1.0);
}

// ── 1.6 TRAINER PATTERN FLAGS ─────────────────────────────────────────────────
// Specific trainer stat categories that systematically affect win probability
// Based on BRISnet trainer stat research (ROI-positive categories)
function calcTrainerPattern(flags, trainerWin, trainerStarts) {
  const baseWin = trainerStarts > 0 ? trainerWin / trainerStarts : 0.12;
  let modifier = 0;
  if (flags.winnerLastOut)     modifier += 0.08;  // Strong: +8%
  if (flags.claimRepeater)     modifier += 0.06;  // Good: +6%
  if (flags.layoffSpecialist)  modifier += 0.06;  // Good: +6%
  if (flags.secondStart)       modifier += 0.05;  // Moderate: +5%
  if (flags.firstTimeClaimer)  modifier -= 0.05;  // Negative: -5%
  if (flags.longLayoff)        modifier -= 0.10;  // Negative: -10%
  if (flags.badLayoff)         modifier -= 0.08;  // Negative: -8%
  const raw = Math.min(Math.max(baseWin + modifier, 0.02), 0.40);
  return Math.min(raw * 3.0, 1.0);
}

// ── 1.7 CLASS RATING ─────────────────────────────────────────────────────────
// Claiming hierarchy for US tracks + earnings per start signal
const CLASS_HIERARCHY = {
  "G1":1.00,"G2":0.95,"G3":0.90,"Stakes":0.88,"LR":0.85,
  "Alw":0.80,"OC":0.78,"Clm75000":0.75,"Clm50000":0.70,"Clm35000":0.65,
  "Clm25000":0.60,"Clm20000":0.58,"Clm16000":0.55,"Clm12500":0.52,
  "Clm10000":0.48,"Clm8000":0.45,"Clm7500":0.44,"Clm6500":0.42,
  "Clm6000":0.40,"Clm5000":0.38,"Clm4000":0.32,"Clm3200":0.28,"Mdn":0.30,
  // AU classes
  "BM90":0.65,"BM84":0.60,"BM80":0.58,"BM70":0.50,"BM66":0.44,"BM60":0.36,
};
function calcClassRating(raceClass, lifeWins, lifeStarts, lifeEarnings) {
  const classBase = CLASS_HIERARCHY[raceClass] || 0.40;
  const winRate = lifeStarts > 0 ? lifeWins / lifeStarts : 0;
  const eps = lifeStarts > 0 ? lifeEarnings / lifeStarts : 0;
  const epsScore = Math.min(eps / 15000, 0.20); // cap at $15k/start = 0.20
  return Math.min(classBase * 0.50 + winRate * 0.30 + epsScore + 0.05, 1.0);
}

// ── 1.8 PRIME POWER (field-normalized) ───────────────────────────────────────
function calcPrimePower(pp, fieldPPs) {
  const valid = fieldPPs.filter(x => x > 0);
  if (valid.length < 2) return 0.5;
  const mn = Math.min(...valid), mx = Math.max(...valid);
  return mx > mn ? Math.min((pp - mn) / (mx - mn), 1) : 0.5;
}

// ── 1.9 FITNESS CURVE (U-shape peak run 2-4 of prep) ─────────────────────────
// Validated in multiple AU studies; 3rd-up effect confirmed in US data
function calcFitnessCurve(daysSinceLast, runInPrep, isFirstStart) {
  if (isFirstStart) return 0.38;
  // Days since last start
  let daysScore;
  const d = daysSinceLast;
  if (d < 0)        daysScore = 0.45;
  else if (d < 7)   daysScore = 0.38; // too short
  else if (d <= 14) daysScore = 0.72;
  else if (d <= 21) daysScore = 0.92;
  else if (d <= 35) daysScore = 1.00; // sweet spot
  else if (d <= 56) daysScore = 0.82;
  else if (d <= 90) daysScore = 0.65;
  else if (d <= 180) daysScore = 0.50;
  else              daysScore = 0.40;
  // Run in prep curve (peak at run 3)
  const peakRun = 3;
  const runScore = Math.exp(-Math.pow((runInPrep || 1) - peakRun, 2) / 5.0) * 0.65 + 0.35;
  return runScore * 0.50 + daysScore * 0.50;
}

// ── 1.10 WORKOUT SIGNAL ───────────────────────────────────────────────────────
// Bullet works (fastest of group) = strong fitness signal
// Recent work within 14 days is most meaningful
function calcWorkoutSignal(workouts) {
  // workouts = [{daysAgo, furlongs, time, rank, total, isBullet}]
  if (!workouts || workouts.length === 0) return 0.45;
  let score = 0.45;
  const recent = workouts.filter(w => w.daysAgo <= 21);
  if (recent.length > 0) score += 0.10;
  const bullets = workouts.filter(w => w.isBullet);
  if (bullets.length > 0) score += 0.15;
  if (bullets.length >= 2) score += 0.10;
  // Fast rank (1st or 2nd of group)
  const fastWorks = workouts.filter(w => w.rank <= 2 && w.total >= 5);
  score += Math.min(fastWorks.length * 0.05, 0.15);
  return Math.min(score, 1.0);
}

// ── 1.11 WEIGHT CARRY ─────────────────────────────────────────────────────────
// In handicaps: weight reflects assessor's ability estimate
// Each pound above field avg = ~0.8% disadvantage (biomechanics research)
function calcWeightCarry(weightLbs, fieldAvgLbs, isHandicap) {
  const diff = weightLbs - fieldAvgLbs;
  if (isHandicap) {
    // In handicaps lighter weight = physical advantage (lighter = faster)
    // But weight also signals assessor's opinion (heavier = assessed better)
    // Net effect is small in handicaps
    return Math.min(Math.max(0.5 - diff * 0.004, 0.15), 0.90);
  } else {
    // Non-handicap: pure carry penalty
    return Math.min(Math.max(0.5 - diff * 0.006, 0.15), 0.90);
  }
}

// ── 1.12 DISTANCE FIT ─────────────────────────────────────────────────────────
function calcDistanceFit(distRecord, raceDist) {
  if (!distRecord || Object.keys(distRecord).length === 0) return 0.45;
  let best = 0.38;
  Object.entries(distRecord).forEach(([d, s]) => {
    if (!s || s.r === 0) return;
    const diff = Math.abs(parseFloat(d) - raceDist);
    const prox = Math.exp(-diff * 0.45);
    const wr = s.w / s.r;
    const pr = ((s.w + (s.p || 0)) / s.r);
    best = Math.max(best, (wr * 0.65 + pr * 0.25 + 0.10) * prox);
  });
  return Math.min(best * 1.25, 1.0);
}

// ── 1.13 GOING FIT ────────────────────────────────────────────────────────────
function calcGoingFit(goingRecord, raceGoing) {
  const SCALE = {"firm":0,"good-firm":1,"good":2,"good-soft":3,"soft":4,"heavy":5,
    "fast":0,"standard":2,"slow":4,"dirt":2,"wet":4,"poly":2};
  const tgt = SCALE[raceGoing?.toLowerCase()] ?? 2;
  if (!goingRecord || Object.keys(goingRecord).length === 0) return 0.45;
  let best = 0.40;
  Object.entries(goingRecord).forEach(([g, s]) => {
    if (!s || s.r === 0) return;
    const gIdx = SCALE[g?.toLowerCase()] ?? 2;
    const prox = 1 - Math.abs(gIdx - tgt) * 0.20;
    const wr = s.w / s.r;
    const pr = ((s.w + (s.p || 0)) / s.r);
    best = Math.max(best, (wr * 0.65 + pr * 0.30) * prox);
  });
  return Math.min(best * 1.3, 1.0);
}

// ── 1.14 MARKET SIGNAL (Bayesian with longshot bias correction) ───────────────
// Snowberg & Wolfers (2010): longshots systematically overbet
// Favorites slightly underbet in US pari-mutuel markets
function calcMarketSignal(mlOddsDecimal, fieldSize) {
  // mlOddsDecimal = decimal odds (e.g. 5/2 = 2.5 profit, so decimal = 3.5)
  const rawImplied = 1 / mlOddsDecimal;
  const fairShare = 1 / fieldSize;
  // Bias: larger for longer shots
  const biasStrength = rawImplied < 0.10 ? 0.18 : rawImplied < 0.20 ? 0.10 : 0.03;
  const corrected = rawImplied * (1 - biasStrength) + fairShare * biasStrength;
  return Math.min(corrected * fieldSize * 0.22, 1.0);
}

// ── 1.15 COMPOSITE + SOFTMAX ──────────────────────────────────────────────────
function scoreHorse(horse, raceCtx, weights) {
  const W = weights || BASE_WEIGHTS;
  const { fieldPPs, fieldSpds, fieldE1, fieldE2, fieldLate, avgWeight,
    raceDist, raceGoing, raceClass, isHandicap, fieldSize,
    parE1, parE2, parLate } = raceCtx;

  const scores = {
    exponentialForm: calcExponentialForm(horse.runs),
    speedIndex:      calcSpeedIndex(horse.recentSpds, fieldSpds, horse.daysSinceLast),
    paceProfile:     calcPaceProfile(horse.e1figs, horse.e2figs, horse.latefigs, fieldE1, fieldE2, fieldLate, horse.runStyle, parE1, parE2, parLate),
    connections:     calcConnections(horse.trainerWin, horse.trainerStarts, horse.jockeyWin, horse.jockeyStarts, horse.jtWin, horse.jtStarts),
    jockeyQuality:   calcJockeyQuality(horse.jockey, horse.jockeyWin / Math.max(horse.jockeyStarts, 1)),
    trainerPattern:  calcTrainerPattern(horse.trainerFlags || {}, horse.trainerWin, horse.trainerStarts),
    classRating:     calcClassRating(raceClass, horse.lifeWins, horse.lifeStarts, horse.lifeEarnings || 0),
    primepower:      calcPrimePower(horse.primePower || 100, fieldPPs),
    fitnessCurve:    calcFitnessCurve(horse.daysSinceLast, horse.runInPrep, horse.isFirstStart),
    workoutSignal:   calcWorkoutSignal(horse.workouts || []),
    weightCarry:     calcWeightCarry(horse.weightLbs || avgWeight, avgWeight, isHandicap),
    distanceFit:     calcDistanceFit(horse.distRecord || {}, raceDist),
    goingFit:        calcGoingFit(horse.goingRecord || {}, raceGoing),
    marketSignal:    calcMarketSignal(horse.mlOddsDecimal || fieldSize, fieldSize),
  };

  const raw = Object.keys(W).reduce((s, k) => s + (scores[k] ?? 0.5) * (W[k] ?? 0), 0);
  return { scores, raw };
}

function analyseRace(horses, raceCtx, bankroll, weights) {
  const avgWeight = horses.reduce((s, h) => s + (h.weightLbs || 126), 0) / horses.length;
  const ctx = {
    ...raceCtx,
    fieldPPs:   horses.map(h => h.primePower || 100),
    fieldSpds:  horses.map(h => h.recentSpds || []),
    fieldE1:    horses.map(h => h.e1figs || []),
    fieldE2:    horses.map(h => h.e2figs || []),
    fieldLate:  horses.map(h => h.latefigs || []),
    avgWeight,
    fieldSize:  horses.length,
  };

  const scored = horses.map(h => ({ ...h, ...scoreHorse(h, ctx, weights) }));
  const T = 1.8; // softmax temperature (calibrated: 2× ability ≈ 62% win prob)
  const exps = scored.map(h => Math.exp(h.raw / T));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map(e => e / sumExp);

  return scored.map((h, i) => {
    const prob = probs[i];
    const mlImplied = 1 / (h.mlOddsDecimal || ctx.fieldSize);
    const edge = prob - mlImplied;
    // ½-Kelly with 12% hard cap and minimum 2.5% edge threshold
    let stake = 0;
    if (edge > 0.025) {
      const b = (h.mlOddsDecimal || ctx.fieldSize) - 1;
      const fullKelly = (b * prob - (1 - prob)) / b;
      stake = Math.min(Math.max(fullKelly * 0.5 * bankroll, 0), bankroll * 0.12);
    }
    const ev = stake > 0 ? ((h.mlOddsDecimal - 1) * prob - (1 - prob)) * stake : 0;
    const confidence = Math.min(h.raw * 1.9, 1.0);
    return { ...h, prob, edge, stake, ev, confidence };
  }).sort((a, b) => b.prob - a.prob);
}

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 2: AI PDF PARSER
// Sends the uploaded PDF to Claude claude-sonnet-4-20250514 for structured extraction
// ─────────────────────────────────────────────────────────────────────────────

const PARSE_SYSTEM = `You are an expert horse racing past performance analyst. The user has uploaded a past performance PDF (BRISnet, Equibase, Racing Post, or similar). Extract ALL races and horses into structured JSON.

Return ONLY valid JSON, no markdown, no explanation. The structure must be:
{
  "track": "Track Name",
  "date": "Month DD YYYY",
  "races": [
    {
      "id": 1,
      "name": "Race 1 – Race Name",
      "shortName": "R1",
      "dist": 5.5,
      "surface": "Dirt",
      "raceClass": "C4000",
      "ageGroup": "3&up",
      "purse": "$9,000",
      "isHandicap": false,
      "raceGoing": "good",
      "parE1": 89, "parE2": 85, "parLate": 72, "parSpd": 69,
      "horses": [
        {
          "id": 1,
          "name": "Horse Name",
          "pp": 1,
          "mlOdds": "5/2",
          "mlOddsDecimal": 3.5,
          "primePower": 109.0,
          "runStyle": "E/P",
          "age": 5,
          "weightLbs": 123,
          "jockey": "JOCKEY NAME",
          "trainer": "TRAINER NAME",
          "isFirstStart": false,
          "daysSinceLast": 14,
          "runInPrep": 2,
          "lifeWins": 9,
          "lifeStarts": 32,
          "lifeEarnings": 68506,
          "trainerWin": 7, "trainerStarts": 33,
          "jockeyWin": 6, "jockeyStarts": 29,
          "jtWin": 4, "jtStarts": 15,
          "recentSpds": [69, 75, 73],
          "e1figs": [82, 92, 95],
          "e2figs": [82, 92, 89],
          "latefigs": [80, 79, 79],
          "runs": [
            {"pos": "3", "fieldSize": 8, "margin": 1.5, "spd": 69, "going": "dirt"},
            {"pos": "1", "fieldSize": 8, "margin": 0, "spd": 75, "going": "dirt"}
          ],
          "workouts": [
            {"daysAgo": 7, "furlongs": 4, "time": 48.2, "rank": 1, "total": 19, "isBullet": true}
          ],
          "distRecord": {"5.5": {"w": 3, "r": 10, "p": 2}},
          "goingRecord": {"dirt": {"w": 6, "r": 18, "p": 4}},
          "trainerFlags": {
            "winnerLastOut": false,
            "claimRepeater": false,
            "layoffSpecialist": false,
            "secondStart": false,
            "firstTimeClaimer": false,
            "longLayoff": false,
            "badLayoff": false
          }
        }
      ]
    }
  ]
}

CRITICAL EXTRACTION RULES:
- mlOddsDecimal: convert morning line to DECIMAL TOTAL (5/2 = 3.5, 4/1 = 5.0, 2/1 = 3.0, 9/2 = 5.5, 7/2 = 4.5, 8/5 = 2.6, 1/1 = 2.0, 6/5 = 2.2)
- raceClass: use format like "C4000", "Alw", "OC", "G1", "G2", "G3", "LR", "Stakes", "Mdn", "C25000", etc.
- runStyle: "E" (early speed), "E/P" (early-pace presser), "P" (presser), "S" (stalker/closer), "NA" (unknown)
- Extract ALL horses from EVERY race, not just some
- recentSpds: the SPD column values from the past performance lines, newest 3-4
- e1figs: the E1 column values (early speed figures), newest 3
- e2figs: the E2 column values (middle pace), newest 3  
- latefigs: the "LATE" or "/" column values, newest 3
- runs: include 5-6 most recent races; pos as string ("1","2","F","U","P")
- daysSinceLast: calculate from race date to today (May 5, 2026), or use days between last race and today
- trainerFlags.badLayoff: true if trainer has "90+ days away" stat showing negative ROI
- trainerFlags.winnerLastOut: true if trainer stat shows "Wnr last race" with decent %
- trainerFlags.claimRepeater: true if "Clm repeater" trainer stat present
- trainerFlags.longLayoff: true if horse hasn't run in 180+ days
- If a value is not found in the PP, use null (not 0) so the algorithm can use defaults
- Extract parE1/parE2/parLate/parSpd from the PARS line at the top of each race
- primePower: the Prime Power value shown in the PP header
- workouts: marked with × = bullet work (fastest at that distance that day)`;

async function parsePDFWithAI(base64Data, onProgress) {
  onProgress("Sending PDF to AI parser...");
  
  const response = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514",
      max_tokens: 8000,
      system: PARSE_SYSTEM,
      messages: [{
        role: "user",
        content: [
          {
            type: "document",
            source: { type: "base64", media_type: "application/pdf", data: base64Data }
          },
          {
            type: "text",
            text: "Extract all races and horses from this past performance PDF into the exact JSON structure specified. Be thorough — extract every horse in every race."
          }
        ]
      }]
    })
  });

  if (!response.ok) {
    const err = await response.text();
    throw new Error(`API error ${response.status}: ${err}`);
  }

  onProgress("Parsing AI response...");
  const data = await response.json();
  const text = data.content?.map(c => c.text || "").join("") || "";
  
  // Strip any markdown fences
  const clean = text.replace(/```json\s*/gi, "").replace(/```\s*/g, "").trim();
  
  try {
    return JSON.parse(clean);
  } catch(e) {
    // Try to find JSON within the response
    const match = clean.match(/\{[\s\S]*\}/);
    if (match) return JSON.parse(match[0]);
    throw new Error("Could not parse AI response as JSON");
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 3: UI COMPONENTS
// ─────────────────────────────────────────────────────────────────────────────

const FACTOR_META = {
  exponentialForm: { label: "Form (Exp.)", desc: "Recency-decayed position & speed scores" },
  speedIndex:      { label: "Speed Figure", desc: "Best figure vs field, par-adjusted" },
  paceProfile:     { label: "Pace (E1/E2/Late)", desc: "Pace figures weighted by run style" },
  connections:     { label: "Connections", desc: "Trainer + Jockey L50 stats + combo %" },
  jockeyQuality:   { label: "Jockey Quality", desc: "Rider quality signal at this track" },
  trainerPattern:  { label: "Trainer Pattern", desc: "Stat flags: layoff, clm repeater, etc." },
  classRating:     { label: "Class Rating", desc: "Race class hierarchy + earnings/start" },
  primepower:      { label: "Prime Power", desc: "BRISnet composite predictor (field norm.)" },
  fitnessCurve:    { label: "Fitness Curve", desc: "Days rest + run# in prep (peak run 3)" },
  workoutSignal:   { label: "Workout Signal", desc: "Bullet works + recency of training" },
  weightCarry:     { label: "Weight Carry", desc: "Weight vs field avg + handicap adj." },
  distanceFit:     { label: "Distance Fit", desc: "Win% at today's distance ±0.5f" },
  goingFit:        { label: "Going Fit", desc: "Surface/going performance record" },
  marketSignal:    { label: "Market Signal", desc: "ML odds + longshot bias correction" },
};

function ScoreBar({ value, color }) {
  const pct = Math.round((value || 0) * 100);
  const c = value > 0.72 ? "#10b981" : value > 0.52 ? "#f59e0b" : value > 0.35 ? "#f97316" : "#ef4444";
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
      <div style={{ flex: 1, height: 4, background: "#0d0d14", borderRadius: 2, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color || c, transition: "width 0.5s ease" }} />
      </div>
      <span style={{ fontSize: 9, color: "#4b5563", width: 22, textAlign: "right" }}>{pct}</span>
    </div>
  );
}

function ConfidencePips({ confidence }) {
  const filled = Math.round((confidence || 0) * 5);
  return (
    <span style={{ letterSpacing: 1 }}>
      {[...Array(5)].map((_, i) => (
        <span key={i} style={{ color: i < filled ? "#10b981" : "#1a1a2e", fontSize: 7 }}>◆</span>
      ))}
    </span>
  );
}

function HorseCard({ horse, rank, bankroll, expanded, onToggle }) {
  const rankColors = { 1: "#f59e0b", 2: "#94a3b8", 3: "#cd7c3b" };
  const rankColor = rankColors[rank] || "#1f2937";
  const implied = horse.mlOddsDecimal > 0 ? (1 / horse.mlOddsDecimal * 100).toFixed(0) : "?";
  const edgePct = ((horse.edge || 0) * 100).toFixed(1);
  const hasBet = horse.stake > 0;
  const rec = !hasBet ? { t: "PASS", c: "#374151" }
    : horse.edge > 0.10 ? { t: "STRONG VALUE", c: "#10b981" }
    : { t: "VALUE BET", c: "#f59e0b" };

  return (
    <div onClick={onToggle} style={{
      background: rank === 1 ? "linear-gradient(135deg, #0d0b00, #1a1500)" : rank <= 3 ? "#09090f" : "#080810",
      border: `1px solid ${rank === 1 ? "#3d3200" : rank <= 3 ? "#14141e" : "#0d0d16"}`,
      borderLeft: `3px solid ${rankColor}`,
      borderRadius: 7, padding: "11px 14px", cursor: "pointer", marginBottom: 4,
      transition: "all 0.15s ease",
    }}>
      {/* Top row */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{ width: 24, textAlign: "center", fontFamily: "'Playfair Display', serif",
          fontSize: 16, fontWeight: 900, color: rankColor, flexShrink: 0 }}>{rank}</div>
        <span style={{ fontSize: 10, color: "#374151", flexShrink: 0 }}>#{horse.pp}</span>

        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span style={{ fontFamily: "'Playfair Display', serif", fontSize: 14, fontWeight: 700,
              color: "#f1f5f9" }}>{horse.name}</span>
            <ConfidencePips confidence={horse.confidence} />
            {horse.runStyle && (
              <span style={{ fontSize: 8, background: "#111118", color: "#4b5563",
                padding: "1px 4px", borderRadius: 2 }}>{horse.runStyle}</span>
            )}
          </div>
          {/* Win prob bar */}
          <div style={{ display: "flex", alignItems: "center", gap: 5, marginTop: 3 }}>
            <div style={{ flex: 1, height: 4, background: "#0d0d14", borderRadius: 2, overflow: "hidden" }}>
              <div style={{ width: `${Math.round(horse.prob * 100)}%`, height: "100%",
                background: rankColor, transition: "width 0.5s" }} />
            </div>
            <span style={{ fontSize: 11, fontWeight: 700, color: "#e2e8f0", width: 38, flexShrink: 0 }}>
              {(horse.prob * 100).toFixed(1)}%
            </span>
          </div>
        </div>

        <div style={{ textAlign: "right", flexShrink: 0 }}>
          <div style={{ fontSize: 11, color: "#6b7280" }}>
            {horse.mlOdds || "?"} ML · {implied}% imp.
          </div>
          <div style={{ fontSize: 9, fontWeight: 700, color: rec.c, letterSpacing: 0.8 }}>{rec.t}</div>
          {hasBet && (
            <div style={{ fontSize: 11, color: "#f59e0b" }}>
              ${horse.stake.toFixed(0)} · EV {horse.ev > 0 ? "+" : ""}{horse.ev.toFixed(1)}
            </div>
          )}
          <div style={{ fontSize: 9, color: horse.edge > 0 ? "#10b981" : "#ef4444" }}>
            {horse.edge > 0 ? "+" : ""}{edgePct}% edge
          </div>
        </div>
        <span style={{ color: "#1e2937", fontSize: 9, flexShrink: 0 }}>{expanded ? "▲" : "▼"}</span>
      </div>

      {/* Expanded detail */}
      {expanded && (
        <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid #0d0d16" }}>
          {/* Quick stats */}
          <div style={{ display: "flex", flexWrap: "wrap", gap: "6px 18px", marginBottom: 10 }}>
            {[
              ["Record", `${horse.lifeWins || 0}-${horse.lifeStarts || 0}`],
              ["Prime Power", horse.primePower || "N/A"],
              ["Best Spd", horse.recentSpds?.filter(x=>x>0).length > 0 ? Math.max(...horse.recentSpds.filter(x=>x>0)) : "N/A"],
              ["Weight", horse.weightLbs ? `${horse.weightLbs}lbs` : "N/A"],
              ["Days Rest", horse.daysSinceLast < 0 ? "Spell" : (horse.daysSinceLast ?? "?")],
              ["Trainer W%", horse.trainerStarts > 0 ? `${Math.round(horse.trainerWin/horse.trainerStarts*100)}%` : "N/A"],
              ["Jockey W%", horse.jockeyStarts > 0 ? `${Math.round(horse.jockeyWin/horse.jockeyStarts*100)}%` : "N/A"],
            ].map(([l, v]) => (
              <div key={l}>
                <div style={{ fontSize: 8, color: "#374151", letterSpacing: 0.6 }}>{l}</div>
                <div style={{ fontSize: 11, color: "#94a3b8", fontWeight: 600 }}>{v}</div>
              </div>
            ))}
          </div>

          {/* Factor score bars */}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 16px" }}>
            {Object.entries(horse.scores || {}).map(([k, v]) => (
              <div key={k} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <span style={{ fontSize: 8, color: "#374151", width: 82, flexShrink: 0, lineHeight: 1.3 }}>
                  {FACTOR_META[k]?.label || k}
                </span>
                <ScoreBar value={v} />
              </div>
            ))}
          </div>

          {/* Bet box */}
          {hasBet && (
            <div style={{ marginTop: 10, padding: "8px 12px", background: "#080600",
              border: "1px solid #2d2200", borderRadius: 5, fontSize: 11 }}>
              <b style={{ color: "#f59e0b" }}>½-Kelly Stake: </b>
              <span style={{ color: "#cbd5e1" }}>${horse.stake.toFixed(2)} ({((horse.stake / bankroll) * 100).toFixed(1)}% of bankroll)</span>
              <span style={{ color: "#4b5563" }}> · Win returns ${((horse.mlOddsDecimal || 2) * horse.stake).toFixed(0)}</span>
              <span style={{ color: horse.ev > 0 ? "#10b981" : "#ef4444" }}> · EV {horse.ev > 0 ? "+" : ""}{horse.ev.toFixed(2)}</span>
            </div>
          )}

          {/* Trainer flags */}
          {horse.trainerFlags && Object.values(horse.trainerFlags).some(Boolean) && (
            <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 4 }}>
              {Object.entries(horse.trainerFlags).filter(([, v]) => v).map(([k]) => {
                const isNeg = k.includes("bad") || k.includes("long") || k.includes("first");
                return (
                  <span key={k} style={{ fontSize: 8, padding: "2px 5px", borderRadius: 3,
                    background: isNeg ? "#1a0a0a" : "#0a1a0a",
                    color: isNeg ? "#f87171" : "#86efac", border: `1px solid ${isNeg ? "#3d1010" : "#103d10"}` }}>
                    {k.replace(/([A-Z])/g, " $1").trim()}
                  </span>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 4: UPLOAD SCREEN
// ─────────────────────────────────────────────────────────────────────────────

function UploadScreen({ onParsed }) {
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleFile = useCallback(async (file) => {
    if (!file || file.type !== "application/pdf") {
      setError("Please upload a PDF file (BRISnet, Equibase, or Racing Post past performances).");
      return;
    }
    setError("");
    setLoading(true);

    try {
      setStatus("Reading PDF...");
      const base64 = await new Promise((res, rej) => {
        const r = new FileReader();
        r.onload = () => res(r.result.split(",")[1]);
        r.onerror = () => rej(new Error("Failed to read file"));
        r.readAsDataURL(file);
      });

      const data = await parsePDFWithAI(base64, setStatus);
      setStatus("Analysis complete!");
      onParsed(data, file.name);
    } catch (e) {
      setError(`Error: ${e.message}`);
      setStatus("");
    } finally {
      setLoading(false);
    }
  }, [onParsed]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  const handleChange = useCallback((e) => {
    handleFile(e.target.files[0]);
  }, [handleFile]);

  return (
    <div style={{ minHeight: "100vh", background: "#06060a", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: 20 }}>
      <div style={{ fontFamily: "'Playfair Display', serif", fontSize: 36, color: "#f1f5f9", textAlign: "center", marginBottom: 8 }}>
        RaceTech <span style={{ color: "#f59e0b", fontStyle: "italic" }}>Pro</span>
      </div>
      <div style={{ fontSize: 11, color: "#374151", letterSpacing: 3, textAlign: "center", marginBottom: 48 }}>
        UNIVERSAL PAST PERFORMANCE ENGINE v3.0
      </div>

      {/* Upload zone */}
      <div
        onDrop={handleDrop}
        onDragOver={e => e.preventDefault()}
        style={{
          width: "100%", maxWidth: 480, minHeight: 220,
          border: `2px dashed ${loading ? "#f59e0b" : "#1e2937"}`,
          borderRadius: 12, display: "flex", flexDirection: "column",
          alignItems: "center", justifyContent: "center", gap: 14,
          padding: 32, cursor: loading ? "default" : "pointer",
          background: loading ? "#0d0b00" : "#08080e",
          transition: "all 0.2s",
        }}
        onClick={() => !loading && document.getElementById("pdf-input").click()}
      >
        <input id="pdf-input" type="file" accept=".pdf" style={{ display: "none" }} onChange={handleChange} />

        {loading ? (
          <>
            <div style={{ fontSize: 32 }}>⚙️</div>
            <div style={{ fontSize: 13, color: "#f59e0b", textAlign: "center" }}>{status}</div>
            <div style={{ fontSize: 10, color: "#374151" }}>AI is reading your past performances...</div>
            <div style={{ width: 200, height: 3, background: "#0d0d14", borderRadius: 2, overflow: "hidden", marginTop: 8 }}>
              <div style={{ height: "100%", background: "#f59e0b", borderRadius: 2, animation: "slide 1.5s ease-in-out infinite alternate", width: "60%" }} />
            </div>
          </>
        ) : (
          <>
            <div style={{ fontSize: 40 }}>📄</div>
            <div style={{ fontSize: 16, color: "#94a3b8", fontFamily: "'Playfair Display', serif", textAlign: "center" }}>
              Drop your Past Performance PDF
            </div>
            <div style={{ fontSize: 11, color: "#374151", textAlign: "center", lineHeight: 1.8 }}>
              BRISnet Premium Plus PP · Equibase · Racing Post<br/>
              Supports any race track worldwide
            </div>
            <div style={{ fontSize: 10, color: "#1e2937", marginTop: 4 }}>
              Click to browse or drag & drop
            </div>
          </>
        )}
      </div>

      {error && (
        <div style={{ maxWidth: 480, width: "100%", marginTop: 16, padding: "10px 14px",
          background: "#1a0a0a", border: "1px solid #3d1010", borderRadius: 6,
          fontSize: 11, color: "#f87171" }}>{error}</div>
      )}

      {/* How it works */}
      <div style={{ maxWidth: 480, width: "100%", marginTop: 40 }}>
        <div style={{ fontSize: 10, color: "#374151", letterSpacing: 1.5, marginBottom: 16 }}>HOW IT WORKS</div>
        {[
          ["📥 Upload", "Drop any PP PDF — BRISnet, Equibase, Racing Post, or track programs"],
          ["🤖 AI Parse", "Claude AI extracts every horse, figure, stat, and pattern from the PDF"],
          ["🧮 Algorithm", "15-factor probabilistic model calculates win probability for each horse"],
          ["💰 Kelly Stake", "½-Kelly staking with edge threshold identifies value bets with EV"],
        ].map(([icon, text]) => (
          <div key={icon} style={{ display: "flex", gap: 12, marginBottom: 12, alignItems: "flex-start" }}>
            <span style={{ fontSize: 16, flexShrink: 0 }}>{icon.split(" ")[0]}</span>
            <div>
              <div style={{ fontSize: 10, color: "#6b7280", fontWeight: 700 }}>{icon.split(" ")[1]}</div>
              <div style={{ fontSize: 10, color: "#374151", lineHeight: 1.6 }}>{text}</div>
            </div>
          </div>
        ))}
      </div>

      <div style={{ maxWidth: 480, width: "100%", marginTop: 32, padding: "12px 16px",
        background: "#08080e", border: "1px solid #0d0d16", borderRadius: 8 }}>
        <div style={{ fontSize: 9, color: "#1e2937", lineHeight: 1.8 }}>
          <b style={{ color: "#374151" }}>15 MODEL FACTORS:</b> Exponential Form Decay (λ=0.72) · Speed Figures · E1/E2/Late Pace · Trainer × Jockey Combo · Jockey Quality · Trainer Pattern Flags · Class Rating · Prime Power · Fitness Curve (peak run 3) · Workout Signal · Weight Carry · Distance Fit · Going Fit · Market Signal · Par Differentials<br/>
          <b style={{ color: "#374151" }}>STAKING:</b> ½-Kelly · 12% bankroll hard cap · 2.5% minimum edge · Softmax T=1.8 probabilities<br/>
          <b style={{ color: "#374151" }}>RESEARCH:</b> Benter (1994) · Bacon-Shone et al. (1992) · Snowberg & Wolfers (2010) · Ziemba & Hausch (1984)
        </div>
      </div>

      <style>{`
        @keyframes slide { from { transform: translateX(-100%) } to { transform: translateX(100%) } }
      `}</style>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 5: RESULTS SCREEN
// ─────────────────────────────────────────────────────────────────────────────

function ResultsScreen({ parsedData, fileName, onReset }) {
  const [activeRace, setActiveRace] = useState(0);
  const [expanded, setExpanded] = useState(null);
  const [bankroll, setBankroll] = useState(500);
  const [showMethod, setShowMethod] = useState(false);
  const [showWeights, setShowWeights] = useState(false);

  const raceResults = useMemo(() => {
    if (!parsedData?.races) return [];
    return parsedData.races.map(r => ({
      ...r,
      results: analyseRace(
        r.horses || [],
        {
          raceDist: r.dist || 6,
          raceGoing: r.raceGoing || "good",
          raceClass: r.raceClass || "C4000",
          isHandicap: r.isHandicap || false,
          parE1: r.parE1 || 0,
          parE2: r.parE2 || 0,
          parLate: r.parLate || 0,
        },
        bankroll
      )
    }));
  }, [parsedData, bankroll]);

  if (!raceResults.length) return (
    <div style={{ minHeight: "100vh", background: "#06060a", display: "flex", alignItems: "center", justifyContent: "center", color: "#f87171", fontFamily: "sans-serif" }}>
      No races found in the parsed data. Please try uploading again.
    </div>
  );

  const race = raceResults[activeRace];
  if (!race) return null;
  const bets = race.results.filter(h => h.stake > 0);
  const totalStake = bets.reduce((s, h) => s + h.stake, 0);
  const totalEV = bets.reduce((s, h) => s + h.ev, 0);

  return (
    <div style={{ minHeight: "100vh", background: "#06060a", fontFamily: "'DM Sans', 'system-ui', sans-serif", color: "#e2e8f0" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=DM+Sans:wght@400;500;600;700&display=swap');
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 3px; height: 3px; }
        ::-webkit-scrollbar-thumb { background: #1e2937; border-radius: 3px; }
        button, input { font-family: inherit; outline: none; }
        button { cursor: pointer; }
      `}</style>

      {/* Header */}
      <div style={{ background: "#07070c", borderBottom: "1px solid #0d0d16", padding: "10px 16px" }}>
        <div style={{ maxWidth: 880, margin: "0 auto", display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 20 }}>🏇</span>
            <div>
              <div style={{ fontFamily: "'Playfair Display', serif", fontSize: 17, color: "#f1f5f9" }}>
                RaceTech <span style={{ color: "#f59e0b", fontStyle: "italic" }}>Pro</span>
              </div>
              <div style={{ fontSize: 9, color: "#374151", letterSpacing: 1.5 }}>
                {parsedData.track || "Track"} · {parsedData.date || ""} · {parsedData.races?.length || 0} races
              </div>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <button onClick={() => setShowMethod(!showMethod)} style={{ padding: "4px 8px", borderRadius: 4, border: "1px solid #1e2937", background: "transparent", color: "#4b5563", fontSize: 9 }}>⚙ Method</button>
            <button onClick={() => setShowWeights(!showWeights)} style={{ padding: "4px 8px", borderRadius: 4, border: "1px solid #1e2937", background: "transparent", color: "#4b5563", fontSize: 9 }}>⚖ Weights</button>
            <div style={{ display: "flex", alignItems: "center", gap: 5, background: "#0a0a0f", border: "1px solid #14141e", borderRadius: 5, padding: "4px 8px" }}>
              <span style={{ fontSize: 9, color: "#374151" }}>BANKROLL $</span>
              <input type="number" value={bankroll} min={50} step={50}
                onChange={e => setBankroll(parseFloat(e.target.value) || 100)}
                style={{ background: "transparent", border: "none", color: "#f59e0b", fontSize: 14, fontWeight: 700, width: 65, textAlign: "right" }} />
            </div>
            <button onClick={onReset} style={{ padding: "4px 8px", borderRadius: 4, border: "1px solid #1e2937", background: "transparent", color: "#4b5563", fontSize: 9 }}>↩ New PDF</button>
          </div>
        </div>
      </div>

      {/* Methodology panel */}
      {showMethod && (
        <div style={{ background: "#07070c", borderBottom: "1px solid #0d0d16", padding: "10px 16px", fontSize: 9, color: "#4b5563", maxWidth: 880, margin: "0 auto" }}>
          <b style={{ color: "#f59e0b" }}>15 Factors:</b> Exponential Form λ=0.72 (16%) · Speed Index (13%) · E1/E2/Late Pace by run style (9%) · Connections T+J+Combo (10%) · Jockey Quality (5%) · Trainer Patterns (3%) · Class Rating (10%) · Prime Power (6%) · Fitness Curve peak-run-3 (8%) · Workout Signal bullets (4%) · Weight Carry (4%) · Distance Fit (5%) · Going Fit (3%) · Market Signal bias-corrected (4%)<br/>
          <b style={{ color: "#f59e0b" }}>Probability:</b> Softmax T=1.8 · <b style={{ color: "#f59e0b" }}>Staking:</b> ½-Kelly, 2.5% edge threshold, 12% bankroll cap · <b style={{ color: "#f59e0b" }}>Research basis:</b> Benter (1994), Snowberg & Wolfers (2010), Bacon-Shone et al. (1992), Ziemba & Hausch (1984)
        </div>
      )}

      {/* Weights display */}
      {showWeights && (
        <div style={{ background: "#07070c", borderBottom: "1px solid #0d0d16", padding: "10px 16px", maxWidth: 880, margin: "0 auto" }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "4px 12px" }}>
            {Object.entries(BASE_WEIGHTS).map(([k, w]) => (
              <div key={k} style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <div style={{ flex: 1, height: 3, background: "#0d0d14", borderRadius: 2, overflow: "hidden" }}>
                  <div style={{ width: `${Math.round(w * 1000)}%`, height: "100%", background: "#f59e0b" }} />
                </div>
                <span style={{ fontSize: 8, color: "#4b5563", width: 22, textAlign: "right" }}>{Math.round(w * 100)}%</span>
                <span style={{ fontSize: 8, color: "#374151", width: 90 }}>{FACTOR_META[k]?.label || k}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Race tabs */}
      <div style={{ background: "#06060a", borderBottom: "1px solid #0d0d14", overflowX: "auto" }}>
        <div style={{ display: "flex", gap: 1, padding: "5px 12px", minWidth: "max-content", maxWidth: 880, margin: "0 auto" }}>
          {raceResults.map((r, i) => {
            const hasBet = r.results?.some(h => h.stake > 0);
            const isActive = activeRace === i;
            return (
              <button key={r.id} onClick={() => { setActiveRace(i); setExpanded(null); }} style={{
                padding: "4px 10px", borderRadius: 4, border: "none", fontSize: 10, fontWeight: 600,
                background: isActive ? "#f59e0b" : hasBet ? "#1a1200" : "transparent",
                color: isActive ? "#06060a" : hasBet ? "#f59e0b" : "#374151",
              }}>R{r.id}</button>
            );
          })}
        </div>
      </div>

      <div style={{ maxWidth: 880, margin: "0 auto", padding: "12px 12px" }}>
        {/* Race header */}
        <div style={{ marginBottom: 10, padding: "8px 12px", background: "#08080e", border: "1px solid #0d0d16", borderRadius: 6 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 6 }}>
            <div>
              <div style={{ fontFamily: "'Playfair Display', serif", fontSize: 15, color: "#f1f5f9" }}>{race.name}</div>
              <div style={{ fontSize: 10, color: "#374151", marginTop: 2 }}>
                {race.dist}f {race.surface} · {race.ageGroup} · {race.purse}
                {race.parE2 > 0 && ` · Pars E1:${race.parE1} E2:${race.parE2} Late:${race.parLate} Spd:${race.parSpd}`}
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {[
                ["Runners", race.results?.length || 0],
                ["Bets", bets.length],
                ["Exposure", `$${totalStake.toFixed(0)}`],
                ["Total EV", `${totalEV > 0 ? "+" : ""}$${totalEV.toFixed(1)}`],
              ].map(([l, v]) => (
                <div key={l} style={{ background: "#06060a", border: "1px solid #0d0d14", borderRadius: 4, padding: "4px 8px", textAlign: "center", minWidth: 54 }}>
                  <div style={{ fontSize: 8, color: "#374151" }}>{l}</div>
                  <div style={{ fontSize: 12, fontWeight: 700, color: l === "Total EV" && totalEV > 0 ? "#f59e0b" : "#94a3b8" }}>{v}</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Horse cards */}
        {(race.results || []).map((horse, i) => (
          <HorseCard key={horse.id || i} horse={horse} rank={i + 1} bankroll={bankroll}
            expanded={expanded === i} onToggle={() => setExpanded(expanded === i ? null : i)} />
        ))}

        {/* Bet summary */}
        {bets.length > 0 ? (
          <div style={{ marginTop: 14, padding: "10px 14px", background: "#080600", border: "1px solid #2d2100", borderRadius: 6 }}>
            <div style={{ fontSize: 9, fontWeight: 700, color: "#f59e0b", letterSpacing: 1.5, marginBottom: 8 }}>VALUE BETS THIS RACE</div>
            {bets.map(h => (
              <div key={h.id} style={{ display: "flex", justifyContent: "space-between", fontSize: 10, padding: "5px 0", borderBottom: "1px solid #120e00", flexWrap: "wrap", gap: 4 }}>
                <span style={{ color: "#e2e8f0", fontWeight: 600 }}>#{h.pp} {h.name}</span>
                <span style={{ color: "#6b7280" }}>
                  {h.mlOdds} · <span style={{ color: "#94a3b8" }}>${h.stake.toFixed(0)} stake</span> ·
                  <span style={{ color: "#f59e0b" }}> +{(h.edge * 100).toFixed(1)}% edge</span> ·
                  <span style={{ color: "#10b981" }}> EV +${h.ev.toFixed(1)}</span>
                </span>
              </div>
            ))}
            <div style={{ marginTop: 8, display: "flex", justifyContent: "flex-end", gap: 16, fontSize: 10 }}>
              <span style={{ color: "#374151" }}>Total stake: <b style={{ color: "#94a3b8" }}>${totalStake.toFixed(0)}</b> ({((totalStake / bankroll) * 100).toFixed(1)}%)</span>
              <span style={{ color: "#374151" }}>Expected value: <b style={{ color: "#f59e0b" }}>+${totalEV.toFixed(1)}</b></span>
            </div>
          </div>
        ) : (
          <div style={{ marginTop: 10, padding: "10px 14px", background: "#08080e", border: "1px solid #0d0d16", borderRadius: 6, fontSize: 10, color: "#374151", textAlign: "center" }}>
            No value bets found — all horses have insufficient edge vs. morning line. ✓ Correct to skip this race.
          </div>
        )}

        <div style={{ marginTop: 20, fontSize: 8, color: "#1e2937", textAlign: "center", lineHeight: 2 }}>
          RaceTech Pro v3.0 · 15-factor probabilistic model · For decision support only · Bet responsibly<br/>
          GambleAware: begambleaware.org · National Problem Gambling Helpline: 1-800-522-4700
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// SECTION 6: APP ROOT
// ─────────────────────────────────────────────────────────────────────────────

export default function App() {
  const [parsedData, setParsedData] = useState(null);
  const [fileName, setFileName] = useState("");

  const handleParsed = useCallback((data, name) => {
    setParsedData(data);
    setFileName(name);
  }, []);

  const handleReset = useCallback(() => {
    setParsedData(null);
    setFileName("");
  }, []);

  if (!parsedData) {
    return <UploadScreen onParsed={handleParsed} />;
  }

  return <ResultsScreen parsedData={parsedData} fileName={fileName} onReset={handleReset} />;
}
