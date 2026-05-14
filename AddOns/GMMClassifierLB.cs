#region Using declarations
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
#endregion

// Author: Luther Barnum
//
// Full-covariance 3-component Gaussian Mixture Model trained by Expectation-
// Maximization with K-means++ initialization and multiple restarts. Designed
// for in-process regime classification on feature vectors derived from
// completed bars (no lookahead).
//
// Numerical stability via Cholesky factorization of regularized covariance.
// All log-probability computations use log-sum-exp normalization.
//
// File format for SaveToFile / LoadFromFile is human-inspectable text. See
// the README accompanying RegimeGMMLondonStratLB for the schema and the
// freeze-the-model workflow.

namespace NinjaTrader.NinjaScript.AddOns.LB
{
    /// <summary>
    /// Multivariate Gaussian with full covariance. Internally stores the
    /// Cholesky factor of (Sigma + regularization*I) for stable log-pdf.
    /// </summary>
    public class FullGaussianLB
    {
        public double[] Mean;
        public double[][] Covariance;   // jagged [dim][dim]

        private double[][] cholL;       // lower-triangular Cholesky factor
        private double cachedLogDet;    // log|Sigma| from 2*sum(log(diag(L)))
        private int dim;
        private bool factorized;

        public int Dimension { get { return dim; } }
        public bool IsFactorized { get { return factorized; } }
        public double LogDeterminant { get { return cachedLogDet; } }

        public FullGaussianLB(int dimension)
        {
            dim = dimension;
            Mean = new double[dim];
            Covariance = new double[dim][];
            for (int i = 0; i < dim; i++)
            {
                Covariance[i] = new double[dim];
                Covariance[i][i] = 1.0;
            }
            factorized = false;
        }

        /// <summary>
        /// Copy mean and covariance into this Gaussian, then Cholesky-factorize
        /// (Cov + regularization*I). Returns false if the matrix is not
        /// positive-definite even after regularization.
        /// </summary>
        public bool SetParameters(double[] mean, double[][] covariance, double regularization)
        {
            for (int i = 0; i < dim; i++)
            {
                Mean[i] = mean[i];
                for (int j = 0; j < dim; j++) Covariance[i][j] = covariance[i][j];
            }
            return Factorize(regularization);
        }

        private bool Factorize(double regularization)
        {
            cholL = new double[dim][];
            for (int i = 0; i < dim; i++) cholL[i] = new double[dim];

            for (int i = 0; i < dim; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    double sum = Covariance[i][j];
                    if (i == j) sum += regularization;
                    for (int k = 0; k < j; k++) sum -= cholL[i][k] * cholL[j][k];

                    if (i == j)
                    {
                        if (sum <= 0 || double.IsNaN(sum) || double.IsInfinity(sum))
                        {
                            factorized = false;
                            return false;
                        }
                        cholL[i][j] = Math.Sqrt(sum);
                    }
                    else
                    {
                        cholL[i][j] = sum / cholL[j][j];
                    }
                }
            }

            cachedLogDet = 0;
            for (int i = 0; i < dim; i++) cachedLogDet += Math.Log(cholL[i][i]);
            cachedLogDet *= 2.0;

            factorized = true;
            return true;
        }

        /// <summary>
        /// log N(x | mu, Sigma) using the factorized Cholesky. Returns
        /// double.NegativeInfinity if unfactorized.
        /// </summary>
        public double LogProbability(double[] x)
        {
            if (!factorized) return double.NegativeInfinity;

            double[] diff = new double[dim];
            for (int i = 0; i < dim; i++) diff[i] = x[i] - Mean[i];

            // Forward substitution: L * y = diff
            double[] y = new double[dim];
            for (int i = 0; i < dim; i++)
            {
                double s = diff[i];
                for (int j = 0; j < i; j++) s -= cholL[i][j] * y[j];
                y[i] = s / cholL[i][i];
            }

            double mahal = 0;
            for (int i = 0; i < dim; i++) mahal += y[i] * y[i];

            return -0.5 * dim * Math.Log(2.0 * Math.PI) - 0.5 * cachedLogDet - 0.5 * mahal;
        }
    }

    /// <summary>
    /// 3-component full-covariance GMM with EM training and component-to-regime
    /// labeling based on a chosen feature dimension's component mean (typically
    /// log-return: component with lowest mean log-return becomes Regime 0,
    /// middle = Regime 1, highest = Regime 2).
    ///
    /// Features are z-score standardized internally using statistics computed
    /// from the training set. The standardization parameters are stored with
    /// the model and applied to incoming feature vectors during classification.
    /// This prevents full-covariance degeneracy when input features span very
    /// different magnitudes (e.g., log returns ~0.001 vs volume z ~1.0).
    /// </summary>
    public class GMM3LB
    {
        public const int K = 3;

        public FullGaussianLB[] Components;
        public double[] Weights;
        public int Dimension { get; private set; }
        public bool IsFitted { get; private set; }
        public int LastIterations { get; private set; }
        public double LogLikelihood { get; private set; }
        public int LastTrainingSamples { get; private set; }

        // Feature standardization parameters, learned during Fit() from the
        // training set. Applied automatically to all inputs to Posterior(),
        // ClassifyRegime(), and RegimePosterior(). Component means and
        // covariances are stored in standardized space.
        public double[] FeatureMean;
        public double[] FeatureStd;

        // Mapping: component index -> regime label (0 = bearish chop,
        // 1 = neutral/active, 2 = bullish drift). Established by
        // LabelByFeatureMean() based on component means.
        public int[] ComponentToRegime;
        public int[] RegimeToComponent;

        private Random rng;

        // Standardize a raw feature vector to z-score space using stored mean/std.
        private double[] Standardize(double[] x)
        {
            double[] z = new double[Dimension];
            for (int i = 0; i < Dimension; i++)
                z[i] = FeatureStd[i] > 1e-12 ? (x[i] - FeatureMean[i]) / FeatureStd[i] : 0;
            return z;
        }

        /// <summary>
        /// Recover the raw-space mean of a component's specified feature
        /// dimension. Use this for diagnostic display so logged values are
        /// in the user's original feature units.
        /// </summary>
        public double UnstandardizedComponentMean(int componentIdx, int featureIdx)
        {
            return FeatureMean[featureIdx]
                 + Components[componentIdx].Mean[featureIdx] * FeatureStd[featureIdx];
        }

        public GMM3LB(int dimension, int seed = 42)
        {
            Dimension = dimension;
            Components = new FullGaussianLB[K];
            Weights = new double[K];
            for (int k = 0; k < K; k++)
            {
                Components[k] = new FullGaussianLB(dimension);
                Weights[k] = 1.0 / K;
            }
            ComponentToRegime = new int[K] { 0, 1, 2 };
            RegimeToComponent = new int[K] { 0, 1, 2 };
            FeatureMean = new double[dimension];
            FeatureStd  = new double[dimension];
            for (int i = 0; i < dimension; i++) FeatureStd[i] = 1.0; // identity until Fit()
            rng = new Random(seed);
            IsFitted = false;
        }

        /// <summary>
        /// Fit GMM by EM. Tries 'restarts' random initializations and keeps
        /// the one with the highest log-likelihood. Returns true if at least
        /// one restart succeeded.
        ///
        /// Training data is z-score standardized using statistics computed
        /// from the training set itself. These statistics are stored in
        /// FeatureMean/FeatureStd and applied automatically during
        /// classification of future inputs.
        ///
        /// Before standardization, each feature column is winsorized to its
        /// [outlierClipPct, 1 - outlierClipPct] empirical percentile range.
        /// Without this, a handful of extreme training bars can capture an
        /// entire component with near-degenerate covariance, producing a
        /// regime that never fires out-of-sample (P(regime) = 0 on normal
        /// bars). The winsorized data drives both the stored standardization
        /// stats and the EM fit, so neither is dominated by outliers and the
        /// three components split the bulk of the distribution. Pass
        /// outlierClipPct &lt;= 0 to disable. Clipping affects training only;
        /// frozen parameters classify raw (unclipped) inputs as before.
        /// </summary>
        public bool Fit(double[][] data, int maxIter = 100, double tol = 1e-4,
                        int restarts = 4, double regularization = 1e-4,
                        double outlierClipPct = 0.01)
        {
            int n = data.Length;
            if (n < Math.Max(30, 3 * Dimension)) return false;

            // ----- Winsorize training features to tame outlier leverage -----
            double[][] clipped = WinsorizeColumns(data, outlierClipPct);

            // ----- Compute and store standardization stats from clipped data -----
            for (int j = 0; j < Dimension; j++) { FeatureMean[j] = 0; FeatureStd[j] = 0; }
            for (int i = 0; i < n; i++)
                for (int j = 0; j < Dimension; j++) FeatureMean[j] += clipped[i][j];
            for (int j = 0; j < Dimension; j++) FeatureMean[j] /= n;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < Dimension; j++)
                {
                    double d = clipped[i][j] - FeatureMean[j];
                    FeatureStd[j] += d * d;
                }
            for (int j = 0; j < Dimension; j++)
            {
                FeatureStd[j] = Math.Sqrt(FeatureStd[j] / Math.Max(1, n - 1));
                if (FeatureStd[j] < 1e-12) FeatureStd[j] = 1.0; // degenerate feature
            }

            // ----- Build standardized copy of clipped training data -----
            double[][] standardized = new double[n][];
            for (int i = 0; i < n; i++)
            {
                standardized[i] = new double[Dimension];
                for (int j = 0; j < Dimension; j++)
                    standardized[i][j] = (clipped[i][j] - FeatureMean[j]) / FeatureStd[j];
            }

            double bestLL = double.NegativeInfinity;
            FullGaussianLB[] bestComps = null;
            double[] bestW = null;
            int bestIter = 0;

            for (int restart = 0; restart < restarts; restart++)
            {
                FullGaussianLB[] comps;
                double[] weights;
                int iters;
                double ll;

                if (TrySingleFit(standardized, maxIter, tol, regularization,
                                 out comps, out weights, out iters, out ll))
                {
                    if (ll > bestLL)
                    {
                        bestLL = ll;
                        bestComps = comps;
                        bestW = weights;
                        bestIter = iters;
                    }
                }
            }

            if (bestComps == null) return false;

            Components = bestComps;
            Weights = bestW;
            LastIterations = bestIter;
            LogLikelihood = bestLL;
            LastTrainingSamples = n;
            IsFitted = true;
            return true;
        }

        private bool TrySingleFit(double[][] data, int maxIter, double tol,
                                  double regularization,
                                  out FullGaussianLB[] comps, out double[] w,
                                  out int iters, out double ll)
        {
            int n = data.Length;
            int d = Dimension;
            comps = null;
            w = null;
            iters = 0;
            ll = double.NegativeInfinity;

            double[][] initMeans = KMeansPlusPlusInit(data);
            double[][] initCov = ComputeGlobalCovariance(data);

            var local = new FullGaussianLB[K];
            for (int k = 0; k < K; k++)
            {
                local[k] = new FullGaussianLB(d);
                if (!local[k].SetParameters(initMeans[k], initCov, regularization))
                    return false;
            }
            double[] wLocal = new double[K] { 1.0 / K, 1.0 / K, 1.0 / K };

            double prevLL = double.NegativeInfinity;
            double currLL = double.NegativeInfinity;

            for (int it = 0; it < maxIter; it++)
            {
                // ---- E-step: compute log-responsibilities ----
                double[,] logResp = new double[n, K];
                currLL = 0;
                for (int i = 0; i < n; i++)
                {
                    double[] logP = new double[K];
                    double maxLog = double.NegativeInfinity;
                    for (int k = 0; k < K; k++)
                    {
                        double lw = Math.Log(Math.Max(wLocal[k], 1e-300));
                        logP[k] = lw + local[k].LogProbability(data[i]);
                        if (logP[k] > maxLog) maxLog = logP[k];
                    }
                    if (double.IsNegativeInfinity(maxLog)) return false;

                    double sumExp = 0;
                    for (int k = 0; k < K; k++) sumExp += Math.Exp(logP[k] - maxLog);
                    double logSum = maxLog + Math.Log(sumExp);
                    currLL += logSum;
                    for (int k = 0; k < K; k++) logResp[i, k] = logP[k] - logSum;
                }

                if (it > 0 && Math.Abs(currLL - prevLL) < tol)
                {
                    prevLL = currLL;
                    iters = it;
                    break;
                }
                prevLL = currLL;
                iters = it + 1;

                // ---- M-step ----
                double[] nK = new double[K];
                double[][] newMeans = new double[K][];
                double[][][] newCovs = new double[K][][];
                for (int k = 0; k < K; k++)
                {
                    newMeans[k] = new double[d];
                    newCovs[k] = new double[d][];
                    for (int j = 0; j < d; j++) newCovs[k][j] = new double[d];
                }

                // means
                for (int i = 0; i < n; i++)
                {
                    for (int k = 0; k < K; k++)
                    {
                        double r = Math.Exp(logResp[i, k]);
                        nK[k] += r;
                        for (int j = 0; j < d; j++) newMeans[k][j] += r * data[i][j];
                    }
                }
                for (int k = 0; k < K; k++)
                {
                    if (nK[k] < 1e-9) return false;
                    for (int j = 0; j < d; j++) newMeans[k][j] /= nK[k];
                }

                // covariances
                for (int i = 0; i < n; i++)
                {
                    for (int k = 0; k < K; k++)
                    {
                        double r = Math.Exp(logResp[i, k]);
                        for (int a = 0; a < d; a++)
                        {
                            double da = data[i][a] - newMeans[k][a];
                            for (int b = 0; b < d; b++)
                            {
                                double db = data[i][b] - newMeans[k][b];
                                newCovs[k][a][b] += r * da * db;
                            }
                        }
                    }
                }
                for (int k = 0; k < K; k++)
                {
                    for (int a = 0; a < d; a++)
                        for (int b = 0; b < d; b++)
                            newCovs[k][a][b] /= nK[k];

                    if (!local[k].SetParameters(newMeans[k], newCovs[k], regularization))
                        return false;
                    wLocal[k] = nK[k] / n;
                }
            }

            comps = local;
            w = wLocal;
            ll = prevLL;
            return true;
        }

        private double[][] KMeansPlusPlusInit(double[][] data)
        {
            int n = data.Length;
            int d = Dimension;
            double[][] centers = new double[K][];
            centers[0] = (double[])data[rng.Next(n)].Clone();

            for (int c = 1; c < K; c++)
            {
                double[] dist2 = new double[n];
                double total = 0;
                for (int i = 0; i < n; i++)
                {
                    double best = double.MaxValue;
                    for (int j = 0; j < c; j++)
                    {
                        double s = 0;
                        for (int dd = 0; dd < d; dd++)
                        {
                            double diff = data[i][dd] - centers[j][dd];
                            s += diff * diff;
                        }
                        if (s < best) best = s;
                    }
                    dist2[i] = best;
                    total += best;
                }
                if (total <= 0)
                {
                    centers[c] = (double[])data[rng.Next(n)].Clone();
                    continue;
                }
                double pick = rng.NextDouble() * total;
                double cum = 0;
                int chosen = n - 1;
                for (int i = 0; i < n; i++)
                {
                    cum += dist2[i];
                    if (cum >= pick) { chosen = i; break; }
                }
                centers[c] = (double[])data[chosen].Clone();
            }
            return centers;
        }

        private double[][] ComputeGlobalCovariance(double[][] data)
        {
            int n = data.Length;
            int d = Dimension;
            double[] m = new double[d];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < d; j++) m[j] += data[i][j];
            for (int j = 0; j < d; j++) m[j] /= n;

            double[][] cov = new double[d][];
            for (int j = 0; j < d; j++) cov[j] = new double[d];
            for (int i = 0; i < n; i++)
            {
                for (int a = 0; a < d; a++)
                {
                    double da = data[i][a] - m[a];
                    for (int b = 0; b < d; b++)
                    {
                        double db = data[i][b] - m[b];
                        cov[a][b] += da * db;
                    }
                }
            }
            double denom = Math.Max(1, n - 1);
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++) cov[a][b] /= denom;
            return cov;
        }

        /// <summary>
        /// Per-dimension winsorization: clip each feature column to its
        /// [p, 1 - p] empirical percentile range. Returns a new array; the
        /// input is not modified. p &lt;= 0 (or too few rows) disables
        /// clipping and returns an unmodified copy.
        /// </summary>
        private double[][] WinsorizeColumns(double[][] data, double p)
        {
            int n = data.Length;
            double[][] outp = new double[n][];
            for (int i = 0; i < n; i++) outp[i] = (double[])data[i].Clone();
            if (p <= 0 || n < 5) return outp;

            double[] col = new double[n];
            for (int j = 0; j < Dimension; j++)
            {
                for (int i = 0; i < n; i++) col[i] = data[i][j];
                Array.Sort(col);
                double lo = Percentile(col, p);
                double hi = Percentile(col, 1.0 - p);
                if (hi <= lo) continue; // degenerate column, leave as-is
                for (int i = 0; i < n; i++)
                {
                    if (outp[i][j] < lo)      outp[i][j] = lo;
                    else if (outp[i][j] > hi) outp[i][j] = hi;
                }
            }
            return outp;
        }

        /// <summary>
        /// Linear-interpolated quantile of an already-sorted array.
        /// </summary>
        private static double Percentile(double[] sorted, double q)
        {
            int n = sorted.Length;
            if (n == 0) return 0;
            if (q <= 0) return sorted[0];
            if (q >= 1) return sorted[n - 1];
            double pos = q * (n - 1);
            int lo = (int)Math.Floor(pos);
            int hi = (int)Math.Ceiling(pos);
            if (lo == hi) return sorted[lo];
            double frac = pos - lo;
            return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
        }

        /// <summary>
        /// Posterior P(k | x) over the 3 components (raw component order,
        /// NOT regime-relabeled). Uses log-sum-exp normalization. The input
        /// vector is standardized internally using the stored FeatureMean/Std.
        /// </summary>
        public double[] Posterior(double[] x)
        {
            double[] z = Standardize(x);
            double[] logP = new double[K];
            double maxLog = double.NegativeInfinity;
            for (int k = 0; k < K; k++)
            {
                double lw = Math.Log(Math.Max(Weights[k], 1e-300));
                logP[k] = lw + Components[k].LogProbability(z);
                if (logP[k] > maxLog) maxLog = logP[k];
            }
            double[] post = new double[K];
            double sumExp = 0;
            for (int k = 0; k < K; k++) sumExp += Math.Exp(logP[k] - maxLog);
            for (int k = 0; k < K; k++) post[k] = Math.Exp(logP[k] - maxLog) / sumExp;
            return post;
        }

        /// <summary>
        /// Hard-assigned semantic regime label for x: 0 (bearish chop),
        /// 1 (neutral), 2 (bullish drift) — per ComponentToRegime mapping.
        /// </summary>
        public int ClassifyRegime(double[] x)
        {
            double[] post = Posterior(x);
            int best = 0;
            for (int k = 1; k < K; k++) if (post[k] > post[best]) best = k;
            return ComponentToRegime[best];
        }

        /// <summary>
        /// Posterior P(regime | x), with regimes 0/1/2 (not raw components).
        /// </summary>
        public double[] RegimePosterior(double[] x)
        {
            double[] post = Posterior(x);
            double[] regPost = new double[K];
            for (int k = 0; k < K; k++) regPost[ComponentToRegime[k]] = post[k];
            return regPost;
        }

        /// <summary>
        /// Assign semantic regime labels to raw components by sorting on the
        /// specified feature dimension's component mean. Lowest mean -> 0,
        /// middle -> 1, highest -> 2. Call this after Fit() with the index
        /// of the log-return feature.
        /// </summary>
        public void LabelByFeatureMean(int featureIndex)
        {
            int[] order = Enumerable.Range(0, K)
                .OrderBy(k => Components[k].Mean[featureIndex])
                .ToArray();
            for (int r = 0; r < K; r++)
            {
                ComponentToRegime[order[r]] = r;
                RegimeToComponent[r] = order[r];
            }
        }

        // -------- Save / Load (human-inspectable text format) --------

        public void SaveToFile(string path, string metadata = null)
        {
            var sb = new StringBuilder();
            var inv = CultureInfo.InvariantCulture;
            sb.AppendLine("# GMM3LB v2");
            sb.AppendLine("# Generated: " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", inv));
            sb.AppendLine("# LogLikelihood: " + LogLikelihood.ToString("R", inv));
            sb.AppendLine("# TrainingSamples: " + LastTrainingSamples);
            sb.AppendLine("# Iterations: " + LastIterations);
            if (!string.IsNullOrEmpty(metadata))
            {
                foreach (var line in metadata.Split(new[] { '\n', '\r' }, StringSplitOptions.RemoveEmptyEntries))
                    sb.AppendLine("# " + line);
            }
            sb.AppendLine("DIM " + Dimension);

            // Standardization stats (v2 addition; v1 files load without these)
            sb.Append("FEATURE_MEAN");
            for (int j = 0; j < Dimension; j++) sb.Append(" " + FeatureMean[j].ToString("R", inv));
            sb.AppendLine();
            sb.Append("FEATURE_STD");
            for (int j = 0; j < Dimension; j++) sb.Append(" " + FeatureStd[j].ToString("R", inv));
            sb.AppendLine();

            sb.Append("WEIGHTS");
            for (int k = 0; k < K; k++) sb.Append(" " + Weights[k].ToString("R", inv));
            sb.AppendLine();

            for (int k = 0; k < K; k++)
            {
                sb.AppendLine("COMP " + k);
                sb.Append("MEAN");
                for (int j = 0; j < Dimension; j++)
                    sb.Append(" " + Components[k].Mean[j].ToString("R", inv));
                sb.AppendLine();
                sb.AppendLine("COV");
                for (int a = 0; a < Dimension; a++)
                {
                    var row = new StringBuilder();
                    for (int b = 0; b < Dimension; b++)
                    {
                        if (b > 0) row.Append(" ");
                        row.Append(Components[k].Covariance[a][b].ToString("R", inv));
                    }
                    sb.AppendLine(row.ToString());
                }
            }
            sb.Append("MAPPING");
            for (int k = 0; k < K; k++) sb.Append(" " + ComponentToRegime[k]);
            sb.AppendLine();

            File.WriteAllText(path, sb.ToString());
        }

        public bool LoadFromFile(string path, double regularization = 1e-4)
        {
            if (!File.Exists(path)) return false;
            var inv = CultureInfo.InvariantCulture;
            var lines = File.ReadAllLines(path)
                            .Select(l => l.Trim())
                            .Where(l => l.Length > 0 && !l.StartsWith("#"))
                            .ToList();
            int idx = 0;
            int parsedDim = -1;
            double[] parsedW = null;
            double[] parsedFeatureMean = null;
            double[] parsedFeatureStd  = null;
            var parsedMeans = new double[K][];
            var parsedCovs = new double[K][][];
            int[] parsedMapping = null;

            while (idx < lines.Count)
            {
                string line = lines[idx];
                string[] tokens = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (tokens.Length == 0) { idx++; continue; }

                switch (tokens[0].ToUpperInvariant())
                {
                    case "DIM":
                        parsedDim = int.Parse(tokens[1], inv);
                        if (parsedDim != Dimension) return false;
                        idx++;
                        break;
                    case "WEIGHTS":
                        parsedW = new double[K];
                        for (int k = 0; k < K; k++) parsedW[k] = double.Parse(tokens[1 + k], inv);
                        idx++;
                        break;
                    case "FEATURE_MEAN":
                        parsedFeatureMean = new double[Dimension];
                        for (int j = 0; j < Dimension; j++)
                            parsedFeatureMean[j] = double.Parse(tokens[1 + j], inv);
                        idx++;
                        break;
                    case "FEATURE_STD":
                        parsedFeatureStd = new double[Dimension];
                        for (int j = 0; j < Dimension; j++)
                            parsedFeatureStd[j] = double.Parse(tokens[1 + j], inv);
                        idx++;
                        break;
                    case "COMP":
                        int compIdx = int.Parse(tokens[1], inv);
                        if (compIdx < 0 || compIdx >= K) return false;
                        idx++;
                        // expect MEAN
                        if (idx >= lines.Count) return false;
                        var meanTok = lines[idx].Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                        if (meanTok[0].ToUpperInvariant() != "MEAN") return false;
                        parsedMeans[compIdx] = new double[Dimension];
                        for (int j = 0; j < Dimension; j++)
                            parsedMeans[compIdx][j] = double.Parse(meanTok[1 + j], inv);
                        idx++;
                        // expect COV header
                        if (idx >= lines.Count) return false;
                        var covHeader = lines[idx].Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                        if (covHeader[0].ToUpperInvariant() != "COV") return false;
                        idx++;
                        parsedCovs[compIdx] = new double[Dimension][];
                        for (int a = 0; a < Dimension; a++)
                        {
                            var row = lines[idx].Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                            parsedCovs[compIdx][a] = new double[Dimension];
                            for (int b = 0; b < Dimension; b++)
                                parsedCovs[compIdx][a][b] = double.Parse(row[b], inv);
                            idx++;
                        }
                        break;
                    case "MAPPING":
                        parsedMapping = new int[K];
                        for (int k = 0; k < K; k++) parsedMapping[k] = int.Parse(tokens[1 + k], inv);
                        idx++;
                        break;
                    default:
                        idx++;
                        break;
                }
            }

            if (parsedDim < 0 || parsedW == null) return false;
            for (int k = 0; k < K; k++)
                if (parsedMeans[k] == null || parsedCovs[k] == null) return false;

            for (int k = 0; k < K; k++)
            {
                if (!Components[k].SetParameters(parsedMeans[k], parsedCovs[k], regularization))
                    return false;
                Weights[k] = parsedW[k];
            }
            if (parsedFeatureMean != null && parsedFeatureStd != null)
            {
                for (int j = 0; j < Dimension; j++)
                {
                    FeatureMean[j] = parsedFeatureMean[j];
                    FeatureStd[j]  = parsedFeatureStd[j] > 1e-12 ? parsedFeatureStd[j] : 1.0;
                }
            }
            // Else: v1 file without standardization. Leave FeatureMean=0, FeatureStd=1
            // (identity). The component means/covs in a v1 file are already in raw space.
            if (parsedMapping != null)
            {
                for (int k = 0; k < K; k++) ComponentToRegime[k] = parsedMapping[k];
                for (int k = 0; k < K; k++) RegimeToComponent[ComponentToRegime[k]] = k;
            }
            IsFitted = true;
            return true;
        }
    }
}
