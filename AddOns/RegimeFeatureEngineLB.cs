#region Using declarations
using System;
using System.Collections.Generic;
#endregion

// Author: Luther Barnum
//
// Feature engine for regime classification. Computes a fixed-length feature
// vector from a contiguous OHLCV history. ALL features use only the
// most-recent COMPLETED bar (index 0) and earlier bars — no lookahead.
//
// Conventions:
//   - All ring buffers passed in must have index 0 = most-recent completed bar.
//   - Higher indices are older bars.
//   - Buffers must contain at least MinBarsRequired bars.
//
// Output: double[FEATURE_COUNT] where the log-return feature lives at
//         IDX_LOG_RETURN. This is the index passed to GMM3LB.LabelByFeatureMean
//         so that components are mapped to regimes by their mean log return.

namespace NinjaTrader.NinjaScript.AddOns.LB
{
    public class RegimeFeatureEngineLB
    {
        public const int FEATURE_COUNT = 10;

        public const int IDX_LOG_RETURN     = 0;
        public const int IDX_VOL_ROLLING    = 1;
        public const int IDX_ATR_NORM       = 2;
        public const int IDX_VOLUME_Z       = 3;
        public const int IDX_VWAP_DIST_N    = 4;
        public const int IDX_TREND_SLOPE    = 5;
        public const int IDX_MOMENTUM_N     = 6;
        public const int IDX_RANGE_EXPAND   = 7;
        public const int IDX_AUTOCORR_1     = 8;
        public const int IDX_VOL_RATIO      = 9;

        public static readonly string[] FeatureNames = new string[FEATURE_COUNT]
        {
            "LogRet", "VolRolling", "ATRnorm", "VolZ", "VWAPdistN",
            "TrendSlope", "Momentum", "RangeExp", "AutoCorr1", "VolRatio"
        };

        // Window parameters (configurable; tune via the strategy properties).
        public int VolWindow       = 20;
        public int AtrWindow       = 14;
        public int VolumeWindow    = 20;
        public int TrendWindow     = 10;
        public int MomentumWindow  = 10;
        public int RangeWindow     = 20;
        public int AutoCorrWindow  = 20;
        public int VolShortWindow  = 5;
        public int VolLongWindow   = 20;

        /// <summary>
        /// Minimum bar count needed before features are valid. The strategy
        /// must guard with CurrentBar &gt;= MinBarsRequired before calling
        /// Compute.
        /// </summary>
        public int MinBarsRequired
        {
            get
            {
                int max = VolWindow;
                if (AtrWindow      > max) max = AtrWindow;
                if (VolumeWindow   > max) max = VolumeWindow;
                if (TrendWindow    > max) max = TrendWindow;
                if (MomentumWindow > max) max = MomentumWindow;
                if (RangeWindow    > max) max = RangeWindow;
                if (AutoCorrWindow > max) max = AutoCorrWindow;
                if (VolLongWindow  > max) max = VolLongWindow;
                return max + 2;
            }
        }

        /// <summary>
        /// Compute the feature vector for the just-closed bar (index 0).
        /// All inputs are arrays where index 0 is the most recent completed
        /// bar; the strategy is responsible for copying values from
        /// Close/High/Low/Volume into these arrays.
        ///
        /// sessionVwap and sessionVwapStdev are the running session-VWAP
        /// statistics maintained by the strategy. If sessionVwapStdev is
        /// not yet meaningful (early in session), pass 0 and the engine
        /// falls back to ATR-normalized distance.
        /// </summary>
        public double[] Compute(
            double[] closes,
            double[] highs,
            double[] lows,
            double[] volumes,
            double sessionVwap,
            double sessionVwapStdev)
        {
            double[] f = new double[FEATURE_COUNT];

            // --- 1. Log return on just-closed bar ---
            f[IDX_LOG_RETURN] = SafeLog(closes[0] / closes[1]);

            // --- 2. Rolling volatility (stdev of log returns) ---
            double[] logRet = new double[VolWindow];
            for (int i = 0; i < VolWindow; i++)
                logRet[i] = SafeLog(closes[i] / closes[i + 1]);
            f[IDX_VOL_ROLLING] = StdDev(logRet);

            // --- 3. ATR (simple average of true range) normalized by price ---
            double atrSum = 0;
            for (int i = 0; i < AtrWindow; i++)
            {
                double tr = Math.Max(highs[i] - lows[i],
                            Math.Max(Math.Abs(highs[i] - closes[i + 1]),
                                     Math.Abs(lows[i]  - closes[i + 1])));
                atrSum += tr;
            }
            double atr = atrSum / AtrWindow;
            f[IDX_ATR_NORM] = closes[0] > 0 ? atr / closes[0] : 0;

            // --- 4. Volume z-score ---
            double[] volWin = new double[VolumeWindow];
            for (int i = 0; i < VolumeWindow; i++) volWin[i] = volumes[i];
            double volMean = Mean(volWin);
            double volStd  = StdDev(volWin);
            f[IDX_VOLUME_Z] = volStd > 0 ? (volumes[0] - volMean) / volStd : 0;

            // --- 5. VWAP distance normalized (session-VWAP std preferred, ATR fallback) ---
            if (sessionVwapStdev > 1e-9)
                f[IDX_VWAP_DIST_N] = (closes[0] - sessionVwap) / sessionVwapStdev;
            else if (atr > 1e-9)
                f[IDX_VWAP_DIST_N] = (closes[0] - sessionVwap) / atr;
            else
                f[IDX_VWAP_DIST_N] = 0;

            // --- 6. Trend slope (OLS of close on bar-index, normalized by close) ---
            f[IDX_TREND_SLOPE] = NormalizedSlope(closes, TrendWindow) / Math.Max(closes[0], 1e-6);

            // --- 7. Rolling momentum (N-bar log return) ---
            f[IDX_MOMENTUM_N] = SafeLog(closes[0] / closes[MomentumWindow]);

            // --- 8. Bar range expansion (current range / avg of prior N) ---
            double curRange = highs[0] - lows[0];
            double rangeSum = 0;
            for (int i = 1; i <= RangeWindow; i++) rangeSum += (highs[i] - lows[i]);
            double avgRange = rangeSum / RangeWindow;
            f[IDX_RANGE_EXPAND] = avgRange > 1e-9 ? curRange / avgRange : 1.0;

            // --- 9. Lag-1 autocorrelation of log returns ---
            double[] acRet = new double[AutoCorrWindow];
            for (int i = 0; i < AutoCorrWindow; i++)
                acRet[i] = SafeLog(closes[i] / closes[i + 1]);
            f[IDX_AUTOCORR_1] = Autocorr1(acRet);

            // --- 10. Realized vol ratio (short / long stdev of log returns) ---
            double[] shortRet = new double[VolShortWindow];
            double[] longRet  = new double[VolLongWindow];
            for (int i = 0; i < VolShortWindow; i++) shortRet[i] = SafeLog(closes[i] / closes[i + 1]);
            for (int i = 0; i < VolLongWindow;  i++) longRet[i]  = SafeLog(closes[i] / closes[i + 1]);
            double sVol = StdDev(shortRet);
            double lVol = StdDev(longRet);
            f[IDX_VOL_RATIO] = lVol > 1e-12 ? sVol / lVol : 1.0;

            return f;
        }

        // ---------------- helpers ----------------

        private static double SafeLog(double r)
        {
            if (r <= 0 || double.IsNaN(r) || double.IsInfinity(r)) return 0;
            return Math.Log(r);
        }

        private static double Mean(double[] x)
        {
            double s = 0;
            for (int i = 0; i < x.Length; i++) s += x[i];
            return s / x.Length;
        }

        private static double StdDev(double[] x)
        {
            if (x.Length < 2) return 0;
            double m = Mean(x);
            double s = 0;
            for (int i = 0; i < x.Length; i++)
            {
                double d = x[i] - m;
                s += d * d;
            }
            return Math.Sqrt(s / (x.Length - 1));
        }

        // OLS slope of closes[i] vs x = -i (so newest = x=0, oldest = x=-(n-1)).
        // Positive slope = recent prices higher than older prices.
        private static double NormalizedSlope(double[] closes, int n)
        {
            double sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;
            for (int i = 0; i < n; i++)
            {
                double x = -i;
                double y = closes[i];
                sumX += x; sumY += y; sumXY += x * y; sumX2 += x * x;
            }
            double denom = n * sumX2 - sumX * sumX;
            if (Math.Abs(denom) < 1e-12) return 0;
            return (n * sumXY - sumX * sumY) / denom;
        }

        private static double Autocorr1(double[] x)
        {
            int n = x.Length;
            if (n < 3) return 0;
            double m = Mean(x);
            double num = 0, den = 0;
            for (int i = 1; i < n; i++) num += (x[i] - m) * (x[i - 1] - m);
            for (int i = 0; i < n; i++) { double d = x[i] - m; den += d * d; }
            return den > 1e-12 ? num / den : 0;
        }
    }
}
