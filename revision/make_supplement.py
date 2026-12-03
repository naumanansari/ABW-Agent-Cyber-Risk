"""Builds the supplementary Table S1 (planted cause on real UCI timelines, Section VIII-O) from
out/e2_semisynth.json and Fig. S1, and writes ../supplement/Supplement_S1.tex with Fig. S1 (learning curves,
../figures/figS1_learning_curves.png). Compile with pdflatex in ../supplement."""
import json
S = json.load(open('out/e2_semisynth.json'))['summary']
g = lambda gam, key: S[gam]["('%s', 'mean')" % key]
rows = [('ABW, design weights', '0', 'ABW'), ('ABW with estimated leakage correction', '0', 'ABWcorr'),
        ('Refitted weights, same structure', '50', 'calib_additive_50'), ('Refitted weights, same structure', '200', 'calib_additive_200'),
        ('Refitted weights, same structure', 'all', 'calib_additive_all'), ('EBM', 'all', 'ebm_all'), ('Gradient boosting', 'all', 'gbm_all')]
body = '\n'.join('%s & %s & %.3f & %.2f & %.3f & %.2f \\\\ \\hline' % (m, l, g('0.0', k + '_f1'), g('0.0', k + '_wlrec'), g('0.5', k + '_f1'), g('0.5', k + '_wlrec')) for m, l, k in rows)
gh = ', '.join('%.3f' % g(x, 'gamma_hat') for x in ('0.0', '0.065', '0.2', '0.5'))
tex = r"""\documentclass[10pt]{article}
\usepackage[margin=2.2cm]{geometry}\usepackage{graphicx}\usepackage{caption}
\begin{document}
\begin{center}{\large\bfseries Supplementary material}\\[2pt]
The Human Factor: A Behavior- and Workload-Aware Risk-Scoring Agent for IT Administrators in Multiagent Cyber Risk Assessment (Access-2026-49168)\end{center}
\setcounter{table}{0}\renewcommand{\thetable}{S\arabic{table}}
\setcounter{figure}{0}\renewcommand{\thefigure}{S\arabic{figure}}
\begin{table}[h]\centering\small
\caption{Attribution against a cause planted into real UCI ticket timelines (Section VIII-O). Three classes; mean of 6 seeds, about 7300 test-period tickets per seed. F1 = macro-F1; Rec = workload-dominant recall; $\gamma$ = injected leakage of load into the lateness indicator. Source: \texttt{revision/out/e2\_semisynth.json} (script \texttt{revision/e2\_semisynth.py}).}
\begin{tabular}{|l|c|c|c|c|c|}\hline
 & & \multicolumn{2}{c|}{$\gamma$ = 0} & \multicolumn{2}{c|}{$\gamma$ = 0.5}\\
\textbf{Method} & \textbf{Labels} & \textbf{F1} & \textbf{Rec} & \textbf{F1} & \textbf{Rec}\\\hline
""" + body + r"""
\end{tabular}\\[4pt]
\parbox{0.9\linewidth}{\footnotesize Leakage estimated by the within-administrator check, Eq.~(7): $\hat\gamma$ = """ + gh + r""" for $\gamma$ = 0, 0.065, 0.2 and 0.5.}
\end{table}
\begin{figure}[h]\centering
\includegraphics[width=0.95\linewidth]{../figures/figS1_learning_curves.png}
\caption{Held-out AUC against the number of labeled training items (learning curves), referred to in Sections VIII-L and IX-B. Left: UCI, per ticket; right: Mendeley, per engineer turn. Fitted models are trained on random subsets of the training period (mean of 10 repetitions; EBM 3); the ABW lines need no labels. Source: \texttt{revision/out/e1\_uci\_learning\_curve.csv} and \texttt{men\_turn\_learning\_curve.csv} (scripts \texttt{e1\_analysis.py}, \texttt{mendeley\_turns\_lc.py}, \texttt{make\_figures\_rev.py}).}
\end{figure}
\end{document}
"""
open('../supplement/Supplement_S1.tex', 'w').write(tex)
print(body); print(gh)
