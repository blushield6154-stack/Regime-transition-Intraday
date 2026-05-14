#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.IO;
using System.Linq;
using System.Windows.Media;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui.Chart;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.AddOns.LB;
using NinjaTrader.NinjaScript.DrawingTools;
using NinjaTrader.NinjaScript.Indicators;
#endregion

// Author: Luther Barnum
//
// =============================================================================
// RegimeGMMLondonStratLB — London Session R0->R2 Regime Transition Strategy
// =============================================================================
//
// Reference: Mesfin (2026) Section 5.2 — "London Session Signal B".
// Reported research metrics: N=289, mean net +5.77 pts, T=5.15, win 64.7%,
// PF 2.42, Sharpe 5.09, permutation p < 0.001. 1-bar-delay reversal: T=-3.56
// (edge destroyed) — making strict next-bar-open execution mandatory.
//
// Defaults reproduce the paper specification:
//   - 15-minute MNQ bars during 03:00–08:30 ET
//   - GMM full-covariance regime classifier on completed bars
//   - Long entry on Regime 0 -> Regime 2 transition with no Regime 1 in
//     prior 2 bars
//   - Entry at next-bar open (Calculate.OnBarClose ensures no same-bar fill)
//   - Exit: 60 minutes (4 bars) or 08:30 ET, whichever first
//   - No stop loss in default config
//
// Configurable extensions (DEFAULT OFF — match paper):
//   - Catastrophic stop (CatastrophicStopTicks > 0)
//   - ATR trailing stop (UseAtrTrail = true)
//   - Volatility stop (UseVolStop = true)
//   - Volume z-score signal gate (VolumeZThreshold != 0)
//   - Markov transition probability gate (TransProbThreshold > 0)
//   - ATR-based position sizing (UseAtrSizing = true)
//
// Architecture:
//   - Helper classes in /AddOns/: GMMClassifierLB.cs, RegimeFeatureEngineLB.cs
//   - Hybrid training: auto-fits on rolling London-session sample window;
//     optional load of frozen parameters from text file (UseFixedParameters)
//   - WFO-safe: relies on CurrentBar counter, not IsFirstTickOfBar
//   - All classification uses just-closed bars only (no lookahead)
//
// See README_RegimeGMMLondonStratLB.md for training/freeze/deployment workflow.

namespace NinjaTrader.NinjaScript.Strategies.LB
{
    public class RegimeGMMLondonStratLB : Strategy
    {
        // ============================ runtime state ============================

        private RegimeFeatureEngineLB featureEngine;
        private GMM3LB                gmm;
        private ATR                   atrIndicator;

        // Rolling training buffer: features collected from London-session bars
        private List<double[]> trainingBuffer;

        // Rolling regime label history for transition-probability calc
        private List<int> regimeWindow;

        // Parallel to regimeWindow: which session each label was classified in.
        // Used by EvaluateSignal to require same-session continuity for the
        // lookback bars, preventing cross-session "transitions" from firing
        // (e.g., yesterday's 8:30 R0 -> today's 3:00 R2).
        private List<int> regimeSessionId;
        private int currentSessionId;

        // Per-session diagnostic counters
        private int[] sessionRegimeCounts;
        private int   sessionR0toR2Transitions;
        private int   sessionInSessionBars;
        private DateTime sessionDiagDate;

        // Session state (reset at session start each day)
        private DateTime currentSessionDate;
        private double   sessionCumPxVol;
        private double   sessionCumPxSqVol;
        private double   sessionCumVol;

        // Daily risk state
        private double dailyRealizedPnL;
        private bool   dailyLockout;
        private int    tradesThisSession;

        // GMM training state
        private bool initialFitCompleted;
        private int  sessionsSinceLastFit;

        // Position tracking
        private int    entryBarNumber;
        private double entryFillPrice;
        private double highestHighSinceEntry;
        private double trailingStopPrice;
        private double entryAtrPoints;

        // Diagnostics
        private int barsSeen;
        private int regimeClassifiedCount;

        // Reusable buffers for feature computation
        private double[] closeBuf;
        private double[] highBuf;
        private double[] lowBuf;
        private double[] volBuf;

        // ============================ lifecycle ============================

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Description = "London session regime-transition long strategy " +
                              "implementing the R0->R2 GMM signal from Mesfin (2026) §5.2.";
                Name = "RegimeGMMLondonStratLB";

                // ---- core NT8 settings ----
                Calculate                              = Calculate.OnBarClose;
                EntriesPerDirection                    = 1;
                EntryHandling                          = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy           = false;  // we manage exits manually
                IsInstantiatedOnEachOptimizationIteration = true;
                IsUnmanaged                            = false;
                TimeInForce                            = TimeInForce.Day;
                BarsRequiredToTrade                    = 30;

                // ---- session window (close-time HHMM convention; see README) ----
                SessionStartHHMM     = 300;
                EntryWindowEndHHMM   = 730;
                HardSessionEndHHMM   = 830;

                // ---- signal logic ----
                NoNeutralLookback     = 2;
                TransProbThreshold    = 0.0;   // 0 = gate off; paper RTH variant used 0.15
                TransProbWindow       = 200;
                VolumeZThreshold      = 0.0;   // 0 = gate off

                // ---- exit logic (paper defaults: time + hard session only) ----
                MaxHoldBars           = 4;     // 4 * 15min = 60min
                CatastrophicStopTicks = 0;     // 0 = no protective stop (paper default)
                UseAtrTrail           = false;
                AtrTrailMultiple      = 2.0;
                UseVolStop            = false;
                VolStopMultiple       = 2.0;

                // ---- position sizing ----
                BaseQuantity          = 1;
                UseAtrSizing          = false;
                TargetRiskDollars     = 50;
                AtrSizingStopMultiple = 2.0;
                MinQuantity           = 1;
                MaxQuantity           = 5;

                // ---- daily risk ----
                DailyMaxLossDollars   = 500;
                MaxTradesPerSession   = 3;

                // ---- feature engine ----
                VolWindow             = 20;
                AtrWindow             = 14;
                VolumeWindow          = 20;
                TrendWindow           = 10;
                MomentumWindow        = 10;
                RangeWindow           = 20;
                AutoCorrWindow        = 20;
                VolShortWindow        = 5;
                VolLongWindow         = 20;

                // ---- GMM training ----
                MinTrainingSamples    = 200;
                MaxTrainingSamples    = 1000;
                RefitEveryNSessions   = 0;     // 0 = train once, then frozen for run
                EMMaxIter             = 100;
                EMRestarts            = 4;
                EMRegularization      = 1e-4;
                RandomSeed            = 42;
                EMOutlierClipPct      = 0.01;  // winsorize training features to [1%, 99%]

                // ---- fixed-params (freeze-the-model workflow) ----
                UseFixedParameters    = false;
                ParametersFilePath    = "";
                AutoSaveAfterFit      = false;

                // ---- logging ----
                LogLevel              = 1;     // 0=silent, 1=normal, 2=verbose
            }
            else if (State == State.Configure)
            {
                // No SetStopLoss/SetProfitTarget here — we manage exits per-entry
                // based on the user's exit-mode toggles. This avoids inheriting
                // stale price-mode stops across trades. See README "Exit modes".
            }
            else if (State == State.DataLoaded)
            {
                atrIndicator = ATR(AtrWindow);

                featureEngine = new RegimeFeatureEngineLB
                {
                    VolWindow      = VolWindow,
                    AtrWindow      = AtrWindow,
                    VolumeWindow   = VolumeWindow,
                    TrendWindow    = TrendWindow,
                    MomentumWindow = MomentumWindow,
                    RangeWindow    = RangeWindow,
                    AutoCorrWindow = AutoCorrWindow,
                    VolShortWindow = VolShortWindow,
                    VolLongWindow  = VolLongWindow
                };

                gmm = new GMM3LB(RegimeFeatureEngineLB.FEATURE_COUNT, RandomSeed);

                int bufSize = featureEngine.MinBarsRequired + 2;
                closeBuf = new double[bufSize];
                highBuf  = new double[bufSize];
                lowBuf   = new double[bufSize];
                volBuf   = new double[bufSize];

                trainingBuffer = new List<double[]>(MaxTrainingSamples + 64);
                regimeWindow   = new List<int>(TransProbWindow + 64);
                regimeSessionId = new List<int>(TransProbWindow + 64);
                currentSessionId = 0;

                sessionRegimeCounts      = new int[3];
                sessionR0toR2Transitions = 0;
                sessionInSessionBars     = 0;
                sessionDiagDate          = DateTime.MinValue;

                currentSessionDate    = DateTime.MinValue;
                initialFitCompleted   = false;
                sessionsSinceLastFit  = 0;
                entryBarNumber        = -1;
                dailyLockout          = false;
                tradesThisSession     = 0;

                // Optional: load frozen parameters from file
                if (UseFixedParameters && !string.IsNullOrEmpty(ParametersFilePath))
                {
                    string fullPath = ResolveParamsPath(ParametersFilePath);
                    try
                    {
                        if (File.Exists(fullPath) && gmm.LoadFromFile(fullPath, EMRegularization))
                        {
                            initialFitCompleted = true;
                            if (LogLevel >= 1)
                                Print(string.Format("[{0}] Loaded fixed GMM parameters from {1}",
                                    Name, fullPath));
                        }
                        else if (LogLevel >= 1)
                        {
                            Print(string.Format("[{0}] Could not load params from {1}; falling back to auto-train",
                                Name, fullPath));
                        }
                    }
                    catch (Exception ex)
                    {
                        if (LogLevel >= 1)
                            Print(string.Format("[{0}] Param load error: {1}; falling back to auto-train",
                                Name, ex.Message));
                    }
                }

                if (LogLevel >= 1) ClearOutputWindow();
            }
        }

        // ============================ main loop ============================

        protected override void OnBarUpdate()
        {
            if (BarsInProgress != 0) return;
            if (CurrentBar < Math.Max(BarsRequiredToTrade, featureEngine.MinBarsRequired)) return;

            barsSeen++;

            DateTime barDate = Time[0].Date;
            int hhmm = ToTime(Time[0]) / 100;
            bool inSessionWindow = hhmm >= SessionStartHHMM && hhmm <= HardSessionEndHHMM;
            bool inEntryWindow   = hhmm >= SessionStartHHMM && hhmm <= EntryWindowEndHHMM;

            // --- Session boundary detection ---
            // Trigger ONLY on the first bar of a new calendar date that falls
            // inside the London window. Without the upper-bound check the first
            // overnight bar of each new date (e.g. 18:15 ET Sunday) would falsely
            // reset session state.
            bool newSessionStart = false;
            if (barDate != currentSessionDate
                && hhmm >= SessionStartHHMM
                && hhmm <= HardSessionEndHHMM)
            {
                // Log the just-ended session's regime statistics before we
                // reset. This appears once per session at verbose level and
                // exposes whether R2 is being found within sessions or only
                // as a cross-session artifact.
                if (LogLevel >= 2 && sessionInSessionBars > 0
                    && sessionDiagDate != DateTime.MinValue)
                {
                    Print(string.Format(
                        "[{0}] session {1:yyyy-MM-dd} | bars={2} R0={3} R1={4} R2={5} | within-session R0->R2={6}",
                        Time[0], sessionDiagDate, sessionInSessionBars,
                        sessionRegimeCounts[0], sessionRegimeCounts[1], sessionRegimeCounts[2],
                        sessionR0toR2Transitions));
                }

                currentSessionDate    = barDate;
                sessionCumPxVol       = 0;
                sessionCumPxSqVol     = 0;
                sessionCumVol         = 0;
                dailyRealizedPnL      = 0;
                dailyLockout          = false;
                tradesThisSession     = 0;
                newSessionStart       = true;
                currentSessionId++;   // each session gets a unique id for continuity checks
                sessionRegimeCounts[0] = sessionRegimeCounts[1] = sessionRegimeCounts[2] = 0;
                sessionR0toR2Transitions = 0;
                sessionInSessionBars     = 0;
                sessionDiagDate          = barDate;
                if (LogLevel >= 2)
                    Print(string.Format("[{0}] New session start (id={1})", Time[0], currentSessionId));
            }

            // --- Update session VWAP (only inside session window) ---
            if (inSessionWindow)
            {
                double typicalPx = (High[0] + Low[0] + Close[0]) / 3.0;
                sessionCumPxVol   += typicalPx * Volume[0];
                sessionCumPxSqVol += typicalPx * typicalPx * Volume[0];
                sessionCumVol     += Volume[0];
            }
            double sessionVwap = sessionCumVol > 0 ? sessionCumPxVol / sessionCumVol : Close[0];
            double vwapVar     = sessionCumVol > 0
                                 ? (sessionCumPxSqVol / sessionCumVol) - sessionVwap * sessionVwap
                                 : 0;
            double sessionVwapStd = vwapVar > 0 ? Math.Sqrt(vwapVar) : 0;

            // --- Copy bar history into feature-engine buffers ---
            int bufSize = closeBuf.Length;
            for (int i = 0; i < bufSize; i++)
            {
                closeBuf[i] = Close[i];
                highBuf[i]  = High[i];
                lowBuf[i]   = Low[i];
                volBuf[i]   = Volume[i];
            }

            // --- Compute feature vector for just-closed bar ---
            double[] features = featureEngine.Compute(
                closeBuf, highBuf, lowBuf, volBuf, sessionVwap, sessionVwapStd);

            // --- Push to training buffer (London-session bars only) ---
            if (inSessionWindow)
            {
                trainingBuffer.Add(features);
                if (trainingBuffer.Count > MaxTrainingSamples)
                    trainingBuffer.RemoveAt(0);
            }

            // --- Decide whether to (re)fit the GMM ---
            bool shouldFit = false;
            if (!initialFitCompleted && trainingBuffer.Count >= MinTrainingSamples)
            {
                shouldFit = true;
            }
            else if (initialFitCompleted && newSessionStart && RefitEveryNSessions > 0
                     && !UseFixedParameters)
            {
                sessionsSinceLastFit++;
                if (sessionsSinceLastFit >= RefitEveryNSessions
                    && trainingBuffer.Count >= MinTrainingSamples)
                {
                    shouldFit = true;
                    sessionsSinceLastFit = 0;
                }
            }

            if (shouldFit)
            {
                bool ok = gmm.Fit(
                    trainingBuffer.ToArray(),
                    EMMaxIter, 1e-4, EMRestarts, EMRegularization, EMOutlierClipPct);
                if (ok)
                {
                    gmm.LabelByFeatureMean(RegimeFeatureEngineLB.IDX_LOG_RETURN);
                    initialFitCompleted = true;
                    LogFitDiagnostics();
                    if (AutoSaveAfterFit && !string.IsNullOrEmpty(ParametersFilePath))
                    {
                        try
                        {
                            string fullPath = ResolveParamsPath(ParametersFilePath);
                            gmm.SaveToFile(fullPath, string.Format(
                                "Saved on {0} | bar {1} | session {2:yyyy-MM-dd}",
                                Time[0], CurrentBar, currentSessionDate));
                            if (LogLevel >= 1)
                                Print(string.Format("[{0}] GMM parameters saved to {1}",
                                    Time[0], fullPath));
                        }
                        catch (Exception ex)
                        {
                            if (LogLevel >= 1)
                                Print(string.Format("[{0}] GMM save error: {1}", Time[0], ex.Message));
                        }
                    }
                }
                else if (LogLevel >= 1)
                {
                    Print(string.Format("[{0}] GMM fit FAILED (samples={1})",
                        Time[0], trainingBuffer.Count));
                }
            }

            // --- Classify just-closed bar (only meaningful if GMM is fitted) ---
            int currentRegime = -1;
            if (initialFitCompleted && inSessionWindow)
            {
                currentRegime = gmm.ClassifyRegime(features);

                // Within-session R0->R2 transition diagnostic. We need to look
                // at the prior regime in the SAME session before we push the
                // current label to the window.
                if (currentRegime == 2 && regimeWindow.Count > 0)
                {
                    int lastIdxBeforePush = regimeWindow.Count - 1;
                    if (regimeSessionId[lastIdxBeforePush] == currentSessionId
                        && regimeWindow[lastIdxBeforePush] == 0)
                    {
                        sessionR0toR2Transitions++;
                    }
                }

                regimeWindow.Add(currentRegime);
                regimeSessionId.Add(currentSessionId);
                int trim = TransProbWindow + NoNeutralLookback + 2;
                if (regimeWindow.Count > trim)
                {
                    regimeWindow.RemoveAt(0);
                    regimeSessionId.RemoveAt(0);
                }
                regimeClassifiedCount++;

                if (currentRegime >= 0 && currentRegime < 3) sessionRegimeCounts[currentRegime]++;
                sessionInSessionBars++;

                if (LogLevel >= 2)
                {
                    double[] post = gmm.RegimePosterior(features);
                    Print(string.Format("[{0}] R={1}  P(R0)={2:F3} P(R1)={3:F3} P(R2)={4:F3}",
                        Time[0], currentRegime, post[0], post[1], post[2]));
                }
            }

            // --- Manage open position (exits) ---
            if (Position.MarketPosition == MarketPosition.Long)
            {
                ManageOpenPosition(hhmm);
            }

            // --- Evaluate entry signal ---
            else if (Position.MarketPosition == MarketPosition.Flat
                     && initialFitCompleted
                     && inEntryWindow
                     && !dailyLockout
                     && tradesThisSession < MaxTradesPerSession)
            {
                if (EvaluateSignal(currentRegime, features))
                {
                    PlaceEntry(features);
                }
            }
        }

        // ============================ signal logic ============================

        private bool EvaluateSignal(int currentRegime, double[] features)
        {
            if (currentRegime != 2) return false;
            if (regimeWindow.Count < 2 + NoNeutralLookback) return false;

            int lastIdx = regimeWindow.Count - 1;
            int curSession = regimeSessionId[lastIdx];

            // Previous bar must exist, be in the SAME London session as the
            // current bar, and be classified R0. The session-id check is
            // critical: without it, a transition from yesterday's last
            // London bar (R0) to today's first London bar (R2) would fire
            // a signal even though 18 hours of overnight trading separates
            // them. The paper's signal is strictly within-session.
            int prevIdx = lastIdx - 1;
            if (prevIdx < 0) return false;
            if (regimeSessionId[prevIdx] != curSession) return false;
            int prevRegime = regimeWindow[prevIdx];
            if (prevRegime != 0) return false;

            // No Regime 1 contamination in prior NoNeutralLookback bars
            // (each must also be in current session — partial-session
            // lookback shouldn't count).
            for (int back = 1; back <= NoNeutralLookback; back++)
            {
                int idx = lastIdx - back;
                if (idx < 0) return false;
                if (regimeSessionId[idx] != curSession) return false;
                if (regimeWindow[idx] == 1) return false;
            }

            // Markov rolling transition gate
            if (TransProbThreshold > 0)
            {
                double p02 = RollingTransitionProb(0, 2);
                if (p02 < TransProbThreshold) return false;
            }

            // Volume z-score gate
            if (VolumeZThreshold != 0
                && features[RegimeFeatureEngineLB.IDX_VOLUME_Z] < VolumeZThreshold)
            {
                return false;
            }

            return true;
        }

        private double RollingTransitionProb(int fromR, int toR)
        {
            int n = regimeWindow.Count;
            if (n < 2) return 0;
            int start = Math.Max(0, n - TransProbWindow);
            int fromCount = 0, toCount = 0;
            for (int i = start; i < n - 1; i++)
            {
                if (regimeWindow[i] == fromR)
                {
                    fromCount++;
                    if (regimeWindow[i + 1] == toR) toCount++;
                }
            }
            return fromCount > 0 ? (double)toCount / fromCount : 0;
        }

        // ============================ entry / exit ============================

        private void PlaceEntry(double[] features)
        {
            double atrPts = atrIndicator[0];
            int qty = ComputeQuantity(atrPts);
            if (qty <= 0) return;

            // Always reset the SetStopLoss state with a ticks-mode value before
            // a new entry to avoid inheriting a stale price-mode stop from a
            // prior trade. If user disabled catastrophic stop AND no trailing,
            // we skip the call entirely (nothing to inherit).
            bool willUseTrail = UseAtrTrail || UseVolStop;
            if (CatastrophicStopTicks > 0 || willUseTrail)
            {
                int resetTicks = CatastrophicStopTicks > 0 ? CatastrophicStopTicks : 1000;
                SetStopLoss("LongEntry", CalculationMode.Ticks, resetTicks, false);
            }

            entryAtrPoints = atrPts;
            entryBarNumber = CurrentBar; // signal bar; fill occurs at next bar's open
            EnterLong(qty, "LongEntry");

            if (LogLevel >= 1)
            {
                double p02 = RollingTransitionProb(0, 2);
                Print(string.Format(
                    "[{0}] SIGNAL R0->R2 | bar={1} | qty={2} | ATR={3:F2} | P(R0->R2)={4:F3} | VolZ={5:F2}",
                    Time[0], CurrentBar, qty, atrPts, p02,
                    features[RegimeFeatureEngineLB.IDX_VOLUME_Z]));
            }
        }

        private int ComputeQuantity(double atrPoints)
        {
            if (!UseAtrSizing || atrPoints <= 0) return BaseQuantity;
            double pointValue = Instrument.MasterInstrument.PointValue;
            double stopPoints = atrPoints * AtrSizingStopMultiple;
            double riskPerContract = stopPoints * pointValue;
            if (riskPerContract <= 0) return BaseQuantity;
            int qty = (int)Math.Floor(TargetRiskDollars / riskPerContract);
            if (qty < MinQuantity) qty = MinQuantity;
            if (qty > MaxQuantity) qty = MaxQuantity;
            return qty;
        }

        private void ManageOpenPosition(int hhmm)
        {
            // 1) Hard session-end exit (paper: 08:30 ET)
            if (hhmm >= HardSessionEndHHMM)
            {
                ExitLong("HardSessionEnd", "LongEntry");
                if (LogLevel >= 1)
                    Print(string.Format("[{0}] EXIT hard session end @ Close={1}", Time[0], Close[0]));
                return;
            }

            // 2) Time-based hold cap (paper: 60 min = 4 bars on 15min)
            int barsHeld = CurrentBar - entryBarNumber;
            if (MaxHoldBars > 0 && barsHeld >= MaxHoldBars)
            {
                ExitLong("TimeStop", "LongEntry");
                if (LogLevel >= 1)
                    Print(string.Format("[{0}] EXIT time stop @ Close={1} (bars={2})",
                        Time[0], Close[0], barsHeld));
                return;
            }

            // 3) Trailing stop updates (only if enabled)
            if (UseAtrTrail || UseVolStop)
            {
                if (High[0] > highestHighSinceEntry) highestHighSinceEntry = High[0];

                double bestStop = trailingStopPrice;

                if (UseAtrTrail)
                {
                    double cand = highestHighSinceEntry - AtrTrailMultiple * atrIndicator[0];
                    if (cand > bestStop) bestStop = cand;
                }
                if (UseVolStop)
                {
                    // Use rolling volatility scaled by price as a stop distance
                    double rollingVol = ComputeRollingLogRetVol(VolWindow);
                    double cand = highestHighSinceEntry - VolStopMultiple * rollingVol * Close[0];
                    if (cand > bestStop) bestStop = cand;
                }

                if (bestStop > trailingStopPrice && bestStop < Close[0])
                {
                    trailingStopPrice = bestStop;
                    SetStopLoss("LongEntry", CalculationMode.Price, trailingStopPrice, false);
                    if (LogLevel >= 2)
                        Print(string.Format("[{0}] Trail stop -> {1:F2}", Time[0], trailingStopPrice));
                }
            }
        }

        private double ComputeRollingLogRetVol(int window)
        {
            if (CurrentBar < window + 1) return 0;
            double m = 0;
            for (int i = 0; i < window; i++)
            {
                double r = Math.Log(Close[i] / Close[i + 1]);
                m += r;
            }
            m /= window;
            double s = 0;
            for (int i = 0; i < window; i++)
            {
                double r = Math.Log(Close[i] / Close[i + 1]);
                s += (r - m) * (r - m);
            }
            return Math.Sqrt(s / (window - 1));
        }

        // ============================ position lifecycle callbacks ============================

        protected override void OnPositionUpdate(Position position, double averagePrice,
                                                 int quantity, MarketPosition marketPosition)
        {
            if (marketPosition == MarketPosition.Long)
            {
                // entryBarNumber was set in PlaceEntry on the signal bar. Do not
                // overwrite here — CurrentBar value during OnPositionUpdate is
                // not guaranteed to match the signal bar.
                entryFillPrice        = averagePrice;
                highestHighSinceEntry = averagePrice; // anchor to fill price
                trailingStopPrice     = 0;            // not yet active
                tradesThisSession++;

                if (LogLevel >= 1)
                    Print(string.Format("[{0}] ENTRY filled @ {1:F2} qty={2}",
                        Time[0], averagePrice, quantity));
            }
            else if (marketPosition == MarketPosition.Flat)
            {
                if (SystemPerformance.AllTrades.Count > 0)
                {
                    var last = SystemPerformance.AllTrades[SystemPerformance.AllTrades.Count - 1];
                    double pnl = last.ProfitCurrency;
                    dailyRealizedPnL += pnl;

                    if (LogLevel >= 1)
                        Print(string.Format(
                            "[{0}] EXIT filled | Entry={1:F2} ATR@entry={2:F2} | Trade PnL={3:C} | DailyPnL={4:C}",
                            Time[0], entryFillPrice, entryAtrPoints, pnl, dailyRealizedPnL));

                    if (DailyMaxLossDollars > 0 && dailyRealizedPnL <= -DailyMaxLossDollars)
                    {
                        dailyLockout = true;
                        if (LogLevel >= 1)
                            Print(string.Format("[{0}] DAILY LOSS LOCKOUT triggered ({1:C})",
                                Time[0], dailyRealizedPnL));
                    }
                }
                entryBarNumber    = -1;
                trailingStopPrice = 0;
            }
        }

        // ============================ helpers ============================

        private string ResolveParamsPath(string path)
        {
            if (string.IsNullOrEmpty(path)) return path;
            if (Path.IsPathRooted(path)) return path;
            return Path.Combine(NinjaTrader.Core.Globals.UserDataDir, path);
        }

        private void LogFitDiagnostics()
        {
            if (LogLevel < 1) return;
            Print(string.Format(
                "[{0}] GMM FIT OK | samples={1} | LL={2:F2} | iters={3}",
                Time[0], gmm.LastTrainingSamples, gmm.LogLikelihood, gmm.LastIterations));
            for (int r = 0; r < 3; r++)
            {
                int compIdx = gmm.RegimeToComponent[r];
                // Unstandardize the component's mean to raw feature units for
                // interpretability — values appear in the same scale as the
                // feature engine produces.
                double meanLogRet = gmm.UnstandardizedComponentMean(compIdx, RegimeFeatureEngineLB.IDX_LOG_RETURN);
                double meanVol    = gmm.UnstandardizedComponentMean(compIdx, RegimeFeatureEngineLB.IDX_VOL_ROLLING);
                Print(string.Format(
                    "    Regime {0} (comp {1}): w={2:F3}  meanLogRet={3:F5}  meanVol={4:F5}",
                    r, compIdx, gmm.Weights[compIdx], meanLogRet, meanVol));
            }
        }

        // ============================ properties ============================

        // ---- session window ----
        [NinjaScriptProperty, Display(Name = "Session start HHMM",            Order = 1,  GroupName = "1. Session")]
        public int SessionStartHHMM { get; set; }
        [NinjaScriptProperty, Display(Name = "Entry window end HHMM",         Order = 2,  GroupName = "1. Session")]
        public int EntryWindowEndHHMM { get; set; }
        [NinjaScriptProperty, Display(Name = "Hard session end HHMM",         Order = 3,  GroupName = "1. Session")]
        public int HardSessionEndHHMM { get; set; }

        // ---- signal ----
        [NinjaScriptProperty, Range(1, 10),    Display(Name = "No-Neutral lookback bars", Order = 1, GroupName = "2. Signal")]
        public int NoNeutralLookback { get; set; }
        [NinjaScriptProperty, Range(0.0, 1.0), Display(Name = "Transition prob threshold (0=off)", Order = 2, GroupName = "2. Signal")]
        public double TransProbThreshold { get; set; }
        [NinjaScriptProperty, Range(20, 2000), Display(Name = "Transition prob rolling window", Order = 3, GroupName = "2. Signal")]
        public int TransProbWindow { get; set; }
        [NinjaScriptProperty, Display(Name = "Volume Z threshold (0=off)", Order = 4, GroupName = "2. Signal")]
        public double VolumeZThreshold { get; set; }

        // ---- exits ----
        [NinjaScriptProperty, Range(0, 100), Display(Name = "Max hold bars (0=off)", Order = 1, GroupName = "3. Exits")]
        public int MaxHoldBars { get; set; }
        [NinjaScriptProperty, Range(0, 10000), Display(Name = "Catastrophic stop ticks (0=off)", Order = 2, GroupName = "3. Exits")]
        public int CatastrophicStopTicks { get; set; }
        [NinjaScriptProperty, Display(Name = "Use ATR trailing stop", Order = 3, GroupName = "3. Exits")]
        public bool UseAtrTrail { get; set; }
        [NinjaScriptProperty, Range(0.1, 20), Display(Name = "ATR trail multiple", Order = 4, GroupName = "3. Exits")]
        public double AtrTrailMultiple { get; set; }
        [NinjaScriptProperty, Display(Name = "Use volatility stop", Order = 5, GroupName = "3. Exits")]
        public bool UseVolStop { get; set; }
        [NinjaScriptProperty, Range(0.1, 20), Display(Name = "Vol stop multiple", Order = 6, GroupName = "3. Exits")]
        public double VolStopMultiple { get; set; }

        // ---- sizing ----
        [NinjaScriptProperty, Range(1, 100), Display(Name = "Base quantity",  Order = 1, GroupName = "4. Sizing")]
        public int BaseQuantity { get; set; }
        [NinjaScriptProperty, Display(Name = "Use ATR-based sizing", Order = 2, GroupName = "4. Sizing")]
        public bool UseAtrSizing { get; set; }
        [NinjaScriptProperty, Range(0.0, 10000), Display(Name = "Target risk $", Order = 3, GroupName = "4. Sizing")]
        public double TargetRiskDollars { get; set; }
        [NinjaScriptProperty, Range(0.1, 20), Display(Name = "ATR sizing stop multiple", Order = 4, GroupName = "4. Sizing")]
        public double AtrSizingStopMultiple { get; set; }
        [NinjaScriptProperty, Range(1, 100), Display(Name = "Min quantity",   Order = 5, GroupName = "4. Sizing")]
        public int MinQuantity { get; set; }
        [NinjaScriptProperty, Range(1, 100), Display(Name = "Max quantity",   Order = 6, GroupName = "4. Sizing")]
        public int MaxQuantity { get; set; }

        // ---- daily risk ----
        [NinjaScriptProperty, Range(0, 100000), Display(Name = "Daily max loss $ (0=off)", Order = 1, GroupName = "5. Risk")]
        public double DailyMaxLossDollars { get; set; }
        [NinjaScriptProperty, Range(1, 50), Display(Name = "Max trades / session", Order = 2, GroupName = "5. Risk")]
        public int MaxTradesPerSession { get; set; }

        // ---- feature engine windows ----
        [NinjaScriptProperty, Range(5, 200), Display(Name = "Vol window",       Order = 1, GroupName = "6. Features")]
        public int VolWindow { get; set; }
        [NinjaScriptProperty, Range(5, 200), Display(Name = "ATR window",       Order = 2, GroupName = "6. Features")]
        public int AtrWindow { get; set; }
        [NinjaScriptProperty, Range(5, 200), Display(Name = "Volume window",    Order = 3, GroupName = "6. Features")]
        public int VolumeWindow { get; set; }
        [NinjaScriptProperty, Range(3, 100), Display(Name = "Trend window",     Order = 4, GroupName = "6. Features")]
        public int TrendWindow { get; set; }
        [NinjaScriptProperty, Range(3, 100), Display(Name = "Momentum window",  Order = 5, GroupName = "6. Features")]
        public int MomentumWindow { get; set; }
        [NinjaScriptProperty, Range(5, 200), Display(Name = "Range window",     Order = 6, GroupName = "6. Features")]
        public int RangeWindow { get; set; }
        [NinjaScriptProperty, Range(5, 200), Display(Name = "Autocorr window",  Order = 7, GroupName = "6. Features")]
        public int AutoCorrWindow { get; set; }
        [NinjaScriptProperty, Range(2, 50),  Display(Name = "Vol-ratio short",  Order = 8, GroupName = "6. Features")]
        public int VolShortWindow { get; set; }
        [NinjaScriptProperty, Range(5, 200), Display(Name = "Vol-ratio long",   Order = 9, GroupName = "6. Features")]
        public int VolLongWindow { get; set; }

        // ---- GMM training ----
        [NinjaScriptProperty, Range(60, 10000), Display(Name = "Min training samples", Order = 1, GroupName = "7. GMM training")]
        public int MinTrainingSamples { get; set; }
        [NinjaScriptProperty, Range(60, 50000), Display(Name = "Max training samples", Order = 2, GroupName = "7. GMM training")]
        public int MaxTrainingSamples { get; set; }
        [NinjaScriptProperty, Range(0, 100),    Display(Name = "Refit every N sessions (0=off)", Order = 3, GroupName = "7. GMM training")]
        public int RefitEveryNSessions { get; set; }
        [NinjaScriptProperty, Range(10, 1000),  Display(Name = "EM max iterations", Order = 4, GroupName = "7. GMM training")]
        public int EMMaxIter { get; set; }
        [NinjaScriptProperty, Range(1, 20),     Display(Name = "EM restarts", Order = 5, GroupName = "7. GMM training")]
        public int EMRestarts { get; set; }
        [NinjaScriptProperty, Range(1e-8, 1e-1), Display(Name = "EM regularization", Order = 6, GroupName = "7. GMM training")]
        public double EMRegularization { get; set; }
        [NinjaScriptProperty, Display(Name = "Random seed", Order = 7, GroupName = "7. GMM training")]
        public int RandomSeed { get; set; }
        [NinjaScriptProperty, Range(0.0, 0.2), Display(Name = "EM outlier clip pct (0=off)", Order = 8, GroupName = "7. GMM training")]
        public double EMOutlierClipPct { get; set; }

        // ---- fixed-params freeze workflow ----
        [NinjaScriptProperty, Display(Name = "Use fixed parameters", Order = 1, GroupName = "8. Parameters file")]
        public bool UseFixedParameters { get; set; }
        [NinjaScriptProperty, Display(Name = "Parameters file path", Order = 2, GroupName = "8. Parameters file")]
        public string ParametersFilePath { get; set; }
        [NinjaScriptProperty, Display(Name = "Auto-save after fit", Order = 3, GroupName = "8. Parameters file")]
        public bool AutoSaveAfterFit { get; set; }

        // ---- logging ----
        [NinjaScriptProperty, Range(0, 2), Display(Name = "Log level (0=silent,1=normal,2=verbose)", Order = 1, GroupName = "9. Logging")]
        public int LogLevel { get; set; }
    }
}
