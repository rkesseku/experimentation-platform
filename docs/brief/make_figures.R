# Reproducible figures for the project brief. Run from the repository root:
#   Rscript docs/brief/make_figures.R
# Inputs: docs/results/real_data.json (python examples/real_data.py),
# examples/results.json (python examples/reproduce_results.py) and
# docs/brief/figure_data.json (PYTHONPATH=src python docs/brief/export_figure_data.py), which
# holds the demo readout and the illustrative null path.

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(grid)
})

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
R <- fromJSON(file.path(HERE, "..", "..", "examples", "results.json"), simplifyVector = FALSE)
FD <- fromJSON(file.path(HERE, "figure_data.json"), simplifyVector = FALSE)
RD <- fromJSON(file.path(HERE, "..", "results", "real_data.json"), simplifyVector = FALSE)
OUT <- file.path(HERE, "figures")
dir.create(OUT, showWarnings = FALSE)

# Figures are saved at their printed size: text column 6.5 in times the qmd width= share.
TEXTW <- 6.5
NAVY <- BRIEF_PAL[["navy"]]; OCHRE <- BRIEF_PAL[["ochre"]]; BRICK <- BRIEF_PAL[["brick"]]
SLATE <- BRIEF_PAL[["slate"]]; TEAL <- BRIEF_PAL[["teal"]]
num <- function(x) as.numeric(unlist(x))

save_side_by_side <- function(plots, rel_widths, file, width, height) {
  ragg::agg_png(file, width = width, height = height, units = "in", res = 300, background = "white")
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(1, length(plots), widths = unit(rel_widths, "null"))))
  for (i in seq_along(plots)) print(plots[[i]], vp = viewport(layout.pos.row = 1, layout.pos.col = i))
  invisible(dev.off())
}
panel_title <- function(txt) labs(subtitle = txt)
TT <- theme(plot.subtitle = element_text(face = "bold", colour = BRIEF_INK, size = rel(0.95)))

# 1 architecture ---------------------------------------------------------------
box <- function(id, x0, y0, w, h, label, kind = "main")
  data.frame(id = id, x = x0 + w / 2, y = y0 + h / 2, w = w, h = h, label = label, kind = kind)
nodes <- rbind(
  box("design", 0.1, 4.05, 1.7, 0.85, "design.py
power / sample
size / MDE"),
  box("assign", 0.1, 2.85, 1.7, 0.85, "assignment.py
SHA-256 buckets
layers"),
  box("real", 0.1, 1.65, 1.7, 0.85, "datasets.py
Criteo (13.98M),
Hillstrom (64k)", "accent"),
  box("sim", 0.1, 0.45, 1.7, 0.85, "simulator.py
ground-truth
data", "accent"),
  box("events", 2.4, 2.25, 1.8, 0.9, "Events
(CSV / parquet,
unit-level rows)", "plain"),
  box("audit", 4.75, 4.05, 2.3, 0.85, "assignment.py audit
SRM chi-square,
hash re-check"),
  box("analysis", 4.75, 2.85, 2.3, 0.85, "analysis.py
Welch, delta method,
CUPED/CUPAC, Holm/BH"),
  box("seq", 4.75, 1.65, 2.3, 0.85, "sequential.py, replay.py
mSPRT, OBF bounds,
A/A and effect replays"),
  box("cate", 4.75, 0.45, 2.3, 0.85, "cate.py, uplift.py
segments, T/X/DR-learners,
uplift curves, AUUC"),
  box("report", 7.45, 2.25, 1.3, 0.9, "report.py
build_readout
JSON"),
  box("api", 9.0, 3.5, 0.95, 0.8, "FastAPI
service", "plain"),
  box("dash", 9.0, 1.1, 0.95, 0.8, "Streamlit
dashboard", "plain")
)
edges <- data.frame(
  x    = c(1.8, 1.8, 1.8, 4.2, 4.2, 4.2, 4.2, 7.05, 7.05, 7.05, 7.05, 8.75, 8.75),
  y    = c(3.27, 2.07, 0.87, 2.95, 2.8, 2.6, 2.45, 4.47, 3.27, 2.07, 0.87, 2.95, 2.45),
  xend = c(2.4, 2.4, 2.4, 4.75, 4.75, 4.75, 4.75, 7.45, 7.45, 7.45, 7.45, 9.0, 9.0),
  yend = c(2.95, 2.7, 2.35, 4.4, 3.27, 2.07, 0.9, 3.1, 2.85, 2.55, 2.3, 3.8, 1.6)
)
p <- diagram_brief(nodes, edges, xlim = c(0, 10), ylim = c(0.2, 5.0), size = 2.6)
w <- 0.92 * TEXTW
save_brief(p, file.path(OUT, "architecture.png"), width = w, height = w * 4.8 / 10)

# 2 peeking ------------------------------------------------------------------------
nk <- R$peeking$null_known_variance
fp <- data.frame(lab = factor(c("Fixed\n(1 look)", "Naive peeking\n(50 looks)", "mSPRT", "O'Brien-\nFleming (5)"),
                              levels = c("Fixed\n(1 look)", "Naive peeking\n(50 looks)", "mSPRT", "O'Brien-\nFleming (5)")),
                 v = c(nk$fixed, nk$naive_peeking, nk$msprt, nk$obf))
a <- ggplot(fp, aes(lab, v, fill = lab)) +
  geom_col(width = 0.66) +
  geom_hline(yintercept = 0.05, linetype = "dashed", linewidth = 0.4, colour = "#444444") +
  annotate("text", x = 3, y = 0.062, label = "nominal 5%", vjust = 0, size = 2.4,
           family = BRIEF_FONT, colour = BRIEF_MUTE) +
  geom_text(aes(label = sprintf("%.3f", v)), vjust = -0.45, size = 2.5, family = BRIEF_FONT,
            colour = BRIEF_INK) +
  scale_fill_manual(values = c(SLATE, BRICK, NAVY, NAVY), guide = "none") +
  scale_y_continuous(limits = c(0, 0.37), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "False-positive rate (no true effect)") +
  panel_title(sprintf("%s simulated A/A tests", format(nk$n_sims, big.mark = ","))) +
  theme_brief(base_size = 8) + TT + theme(axis.text.x = element_text(size = rel(0.85)))
np <- FD$null_path
nl <- data.frame(n = num(np$n_per_arm), d = num(np$estimate), hw = num(np$naive_halfwidth),
                 lo = num(np$cs_low), hi = num(np$cs_high))
hit <- nl[np$first_naive_crossing_index + 1, ]
SER <- c("mSPRT confidence sequence", "naive 95% band", "estimated effect (true = 0)")
b <- ggplot(nl, aes(n)) +
  geom_ribbon(aes(ymin = lo, ymax = hi, fill = SER[1]), alpha = 0.22) +
  geom_hline(yintercept = 0, colour = "#9a9a9a", linewidth = 0.35) +
  geom_line(aes(y = hw, colour = SER[2], linetype = SER[2]), linewidth = 0.5) +
  geom_line(aes(y = -hw, colour = SER[2], linetype = SER[2]), linewidth = 0.5) +
  geom_line(aes(y = d, colour = SER[3], linetype = SER[3]), linewidth = 0.6) +
  geom_point(data = hit, aes(n, d), colour = BRICK, size = 1.6) +
  annotate("segment", x = hit$n - 700, xend = hit$n - 40, y = hit$d + 0.18, yend = hit$d + 0.01,
           colour = "#555555", linewidth = 0.3) +
  annotate("text", x = hit$n - 700, y = hit$d + 0.2, label = "naive test 'wins' here", hjust = 1,
           vjust = 0, size = 2.4, family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = setNames(NAVY, SER[1])) +
  scale_colour_manual(values = setNames(c(BRICK, BRIEF_INK), SER[2:3])) +
  scale_linetype_manual(values = setNames(c("dashed", "solid"), SER[2:3])) +
  scale_x_continuous(labels = label_comma()) +
  labs(x = "units per arm", y = "effect estimate") +
  panel_title(sprintf("One illustrative null experiment (seed %d)", np$seed)) +
  guides(fill = guide_legend(order = 1), colour = guide_legend(order = 2),
         linetype = guide_legend(order = 2)) +
  theme_brief(base_size = 8) + TT +
  theme(legend.position = "inside", legend.position.inside = c(0.99, 0.02),
        legend.justification = c(1, 0), legend.key.width = unit(1.3, "lines"),
        legend.spacing.y = unit(0, "pt"), legend.text = element_text(size = rel(0.85)))
w <- 0.92 * TEXTW
save_side_by_side(list(a, b), c(1, 1.25), file.path(OUT, "peeking.png"), w, 2.3)

# 3 readout: sequential + segments (not used in brief.qmd) -------------------------
out <- FD$readout
s <- out$sequential
sq <- data.frame(n = num(s$n), est = num(s$estimate), lo = num(s$cs_low), hi = num(s$cs_high))
a <- ggplot(sq, aes(n)) +
  geom_ribbon(aes(ymin = lo, ymax = hi, fill = "95% confidence sequence"), alpha = 0.22) +
  geom_hline(yintercept = 0, colour = "#555555", linewidth = 0.35) +
  geom_vline(xintercept = s$rejected_at_n, colour = OCHRE, linetype = "dashed", linewidth = 0.5) +
  geom_line(aes(y = est, colour = "CUPED estimate"), linewidth = 0.55) +
  geom_point(aes(y = est, colour = "CUPED estimate"), size = 0.8) +
  annotate("text", x = s$rejected_at_n + 1500, y = 0.12, hjust = 0, size = 2.3, family = BRIEF_FONT,
           colour = "#8a6410", lineheight = 0.95,
           label = sprintf("mSPRT rejects\nat n=%s", format(s$rejected_at_n, big.mark = ","))) +
  scale_fill_manual(values = NAVY) + scale_colour_manual(values = NAVY) +
  scale_x_continuous(labels = label_comma()) +
  labs(x = "units observed", y = "revenue / user lift") + panel_title("Anytime-valid monitoring") +
  theme_brief(base_size = 8) + TT + theme(legend.position = "inside", legend.position.inside = c(0.99, 0.99), legend.justification = c(1, 1), legend.spacing.y = unit(0, "pt"), legend.key.size = unit(0.65, "lines"), legend.text = element_text(size = rel(0.8)))
ob <- do.call(rbind, lapply(s$obf, function(o) data.frame(f = o$info_fraction, z = o$z, bound = o$bound)))
obl <- rbind(data.frame(f = ob$f, v = ob$bound, s = "O'Brien-Fleming bound"),
             data.frame(f = ob$f, v = ob$z, s = "observed z"))
b <- ggplot(obl, aes(f, v, colour = s, shape = s)) + geom_line(linewidth = 0.55) + geom_point(size = 1.2) +
  scale_colour_manual(values = c(BRICK, NAVY)) + scale_shape_manual(values = c(15, 16)) +
  labs(x = "information fraction", y = "z") + panel_title("Group-sequential checkpoints") +
  theme_brief(base_size = 8) + TT + theme(legend.position = "inside", legend.position.inside = c(0.01, 0.99), legend.justification = c(0, 1), legend.direction = "vertical", legend.key.size = unit(0.65, "lines"), legend.text = element_text(size = rel(0.8)))
sg <- do.call(rbind, lapply(out$segments$segments, function(x)
  data.frame(seg = paste("segment", x$segment), est = x$estimate, lo = x$ci_low, hi = x$ci_high)))
sg$seg <- factor(sg$seg, levels = rev(sg$seg))
c3 <- ggplot(sg, aes(est, seg)) +
  geom_vline(xintercept = 0, colour = "#555555", linewidth = 0.35) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.2, colour = NAVY, linewidth = 0.5) +
  geom_point(colour = NAVY, size = 1.6) +
  labs(x = "effect (95% CI)", y = NULL) + panel_title("Segment effects") +
  theme_brief(base_size = 8, grid = "x") + TT
save_side_by_side(list(a, b, c3), c(1.25, 1, 1), file.path(OUT, "readout_seq.png"), TEXTW, 2.3)

# 4 CUPED + SRM ---------------------------------------------------------------------
cu <- R$cuped$cupac
vr <- data.frame(lab = factor(c("Single pre-period\ncovariate (CUPED)", "Cross-fitted GBM\n(CUPAC)"),
                              levels = c("Single pre-period\ncovariate (CUPED)", "Cross-fitted GBM\n(CUPAC)")),
                 v = c(cu$variance_reduction_pre_period_cuped, cu$variance_reduction_cupac_gbm))
a <- ggplot(vr, aes(lab, 100 * v, fill = lab)) +
  geom_col(width = 0.55) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * v)), vjust = -0.45, size = 2.6, family = BRIEF_FONT,
            colour = BRIEF_INK) +
  scale_fill_manual(values = c(SLATE, NAVY), guide = "none") +
  scale_y_continuous(limits = c(0, 55), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "Variance reduction (%)") +
  panel_title(sprintf("Non-linear outcomes, n=%s, %d datasets", format(cu$n, big.mark = ","), cu$datasets)) +
  theme_brief(base_size = 8) + TT
sr <- R$srm
ks <- c("drop_0.0", "drop_0.01", "drop_0.02", "drop_0.05")
sd <- data.frame(x = c(0, 1, 2, 5), v = 100 * num(sr$flag_rate[ks]))
b <- ggplot(sd, aes(x, v)) +
  geom_line(colour = NAVY, linewidth = 0.6) + geom_point(colour = NAVY, size = 1.5) +
  geom_text(aes(label = sprintf("%.0f%%", v)), vjust = -0.9, size = 2.6, family = BRIEF_FONT,
            colour = BRIEF_INK) +
  scale_y_continuous(limits = c(0, 110), breaks = seq(0, 100, 25)) +
  scale_x_continuous(breaks = 0:5) +
  labs(x = "treated users lost (%)", y = sprintf("SRM flagged (%% of %d runs)", sr$reps)) +
  panel_title(sprintf("SRM detection, n=%s, p<%s", format(sr$n, big.mark = ","), format(sr$alpha_threshold))) +
  theme_brief(base_size = 8) + TT
w <- 0.88 * TEXTW
save_side_by_side(list(a, b), c(1, 1), file.path(OUT, "cuped_srm.png"), w, 1.95)

# 5 readout rendering -----------------------------------------------------------------
fmt_p <- function(p) if (p < 1e-3) sub("e-0?", "e-", sprintf("%.1e", p)) else sprintf("%.3f", p)
rows <- list(c("Metric", "Role", "Effect [95% CI]", "p (Holm)", "Var. red."))
for (mm in out$metrics) {
  e <- mm$effect
  rows[[length(rows) + 1]] <- c(mm$name, mm$role,
                                sprintf("%+.3f [%+.3f, %+.3f]", e$estimate, e$ci_low, e$ci_high),
                                fmt_p(mm$p_adjusted), sprintf("%.1f%%", 100 * mm$variance_reduction))
}
g <- out$guardrails[[1]]
rows[[length(rows) + 1]] <- c(g$name, "guardrail", sprintf("%+.2f (margin %.0f)", g$effect$estimate, g$margin),
                              if (g$p_value < 1e-3) "NI p<1e-3" else sprintf("%.3f", g$p_value),
                              if (isTRUE(g$non_inferior)) "non-inferior" else "FAIL")
xs <- c(0.3, 2.9, 4.1, 6.9, 8.4); y0 <- 3.45
tab <- do.call(rbind, lapply(seq_along(rows), function(i)
  data.frame(x = xs, y = y0 - (i - 1) * 0.5, t = rows[[i]], bold = i == 1)))
q <- out$sequential
crossed <- sum(vapply(q$obf, function(o) isTRUE(o$crossed), logical(1)))
segtxt <- paste0("Segments: ", paste(vapply(out$segments$segments, function(x)
  sprintf("%s %+.2f%s", x$segment, x$estimate, if (isTRUE(x$significant)) "*" else ""), ""),
  collapse = ",  "), "   (* significant after Holm correction)")
lines_df <- data.frame(
  x = 0.3, y = c(4.05, 1.25, 0.65), size = 2.55, col = c(BRIEF_MUTE, BRIEF_INK, BRIEF_INK),
  t = c(sprintf("%s units   |   SRM p = %.3f (no mismatch)   |   hash re-check: %d mismatched",
                format(out$n_units, big.mark = ","), out$srm$p_value, out$assignment_check$mismatched),
        sprintf("Sequential: mSPRT rejected at n = %s of %s   |   O'Brien-Fleming: %d of %d checkpoints crossed",
                format(q$rejected_at_n, big.mark = ","), format(out$n_units, big.mark = ","), crossed, length(q$obf)),
        segtxt))
p <- ggplot() +
  annotate("rect", xmin = 0.05, xmax = 9.95, ymin = 0.1, ymax = 4.95, fill = "white",
           colour = "#9a9a9a", linewidth = 0.45) +
  annotate("text", x = 0.3, y = 4.55, label = paste("Experiment:", out$experiment), hjust = 0,
           family = BRIEF_FONT, fontface = "bold", size = 3.2, colour = BRIEF_INK) +
  annotate("rect", xmin = 6.9, xmax = 9.7, ymin = 4.33, ymax = 4.8, fill = "#e3f0ee", colour = TEAL,
           linewidth = 0.5) +
  annotate("text", x = 8.3, y = 4.565, label = paste("status:", out$status), family = BRIEF_FONT,
           fontface = "bold", size = 2.75, colour = "#24605c") +
  geom_text(data = lines_df, aes(x, y, label = t), hjust = 0, family = BRIEF_FONT, size = 2.55,
            colour = lines_df$col) +
  geom_text(data = tab, aes(x, y, label = t, fontface = ifelse(bold, "bold", "plain")), hjust = 0,
            family = BRIEF_FONT, size = 2.6, colour = BRIEF_INK) +
  annotate("segment", x = 0.3, xend = 9.7, y = y0 - 0.22, yend = y0 - 0.22, colour = "#9a9a9a",
           linewidth = 0.4) +
  coord_cartesian(xlim = c(0, 10), ylim = c(0, 5), expand = FALSE) +
  theme_void(base_family = BRIEF_FONT)
w <- 0.9 * TEXTW
save_brief(p, file.path(OUT, "readout.png"), width = w, height = w / 2.364)

# 6 real data: A/A false-positive rates --------------------------------------------
RULES <- c(fixed = "Fixed\n(1 look)", naive_peeking = "Naive\npeeking", msprt = "mSPRT",
           obf = "O'Brien-\nFleming")
SETS <- list(criteo_visit = "Criteo visit", criteo_conversion = "Criteo conversion",
             hillstrom_visit = "Hillstrom visit", hillstrom_spend = "Hillstrom spend")
aa <- do.call(rbind, lapply(names(SETS), function(k) {
  r <- RD$aa[[k]]
  do.call(rbind, lapply(names(RULES), function(rule) data.frame(
    set = sprintf("%s\n%s units, %s splits", SETS[[k]], format(r$n_units, big.mark = ","),
                  format(r$n_reps, big.mark = ",")),
    rule = RULES[[rule]], v = r$rules[[rule]]$rate,
    lo = r$rules[[rule]]$ci_low, hi = r$rules[[rule]]$ci_high)))
}))
aa$rule <- factor(aa$rule, levels = unname(RULES))
aa$set <- factor(aa$set, levels = unique(aa$set))
p <- ggplot(aa, aes(rule, v, fill = rule)) +
  geom_col(width = 0.66) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.18, linewidth = 0.35, colour = "#444444") +
  geom_hline(yintercept = 0.05, linetype = "dashed", linewidth = 0.35, colour = "#444444") +
  geom_text(aes(y = hi, label = sprintf("%.3f", v)), vjust = -0.5, size = 2.2,
            family = BRIEF_FONT, colour = BRIEF_INK) +
  facet_wrap(~set, nrow = 1) +
  scale_fill_manual(values = c(SLATE, BRICK, NAVY, NAVY), guide = "none") +
  scale_y_continuous(limits = c(0, 0.42), expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = "False-positive rate") +
  theme_brief(base_size = 7.5) +
  theme(axis.text.x = element_text(size = rel(0.78)), strip.text = element_text(size = rel(0.85)),
        panel.spacing = unit(0.6, "lines"))
save_brief(p, file.path(OUT, "real_aa.png"), width = TEXTW, height = 2.35)

# 7 real data: covariate adjustment on Criteo, variance cut ---------------------------
cr <- RD$criteo_readout; cb <- RD$criteo_balance
est_rows <- function(col) {
  m <- cr$metrics[[col]]; cf <- m$cuped_feature
  data.frame(
    metric = col,
    method = c("Unadjusted", sprintf("CUPED (%s)", cf), "CUPAC (LightGBM)", "AIPW (doubly robust)"),
    est = c(m$unadjusted$estimate, m[[paste0("cuped_", cf)]]$estimate, m$cupac_lgbm$estimate,
            cb[[col]]$aipw$estimate),
    lo = c(m$unadjusted$ci_low, m[[paste0("cuped_", cf)]]$ci_low, m$cupac_lgbm$ci_low,
           cb[[col]]$aipw$ci_low),
    hi = c(m$unadjusted$ci_high, m[[paste0("cuped_", cf)]]$ci_high, m$cupac_lgbm$ci_high,
           cb[[col]]$aipw$ci_high))
}
ev <- est_rows("visit")
ev$method <- factor(ev$method, levels = rev(ev$method))
a <- ggplot(ev, aes(100 * est, method)) +
  geom_errorbar(aes(xmin = 100 * lo, xmax = 100 * hi), width = 0.25, colour = NAVY,
                linewidth = 0.5, orientation = "y") +
  geom_point(colour = NAVY, size = 1.5) +
  geom_text(aes(label = sprintf("%.2f", 100 * est)), vjust = -0.9, size = 2.3,
            family = BRIEF_FONT, colour = BRIEF_INK) +
  labs(x = "visit-rate effect (pp, 95% CI)", y = NULL) +
  panel_title(sprintf("Criteo visit, all %s users", format(cr$n, big.mark = ","))) +
  theme_brief(base_size = 8, grid = "x") + TT
cuped_vr <- function(m) m[[paste0("cuped_", m$cuped_feature)]]$variance_reduction
vr_rows <- list(
  c("Criteo visit", "CUPED", cuped_vr(cr$metrics$visit)),
  c("Criteo visit", "CUPAC", cr$metrics$visit$cupac_lgbm$variance_reduction),
  c("Criteo conversion", "CUPED", cuped_vr(cr$metrics$conversion)),
  c("Criteo conversion", "CUPAC", cr$metrics$conversion$cupac_lgbm$variance_reduction))
hm <- RD$hillstrom$comparisons
for (arm in c("mens", "womens")) for (col in c("visit", "spend")) {
  lab <- sprintf("Hillstrom %s, %s", col, if (arm == "mens") "men's" else "women's")
  vr_rows[[length(vr_rows) + 1]] <- c(lab, "CUPED", hm[[arm]]$metrics[[col]]$cuped_history$variance_reduction)
  vr_rows[[length(vr_rows) + 1]] <- c(lab, "CUPAC", hm[[arm]]$metrics[[col]]$cupac_gbm$variance_reduction)
}
vr <- as.data.frame(do.call(rbind, vr_rows), stringsAsFactors = FALSE)
names(vr) <- c("set", "method", "v"); vr$v <- as.numeric(vr$v)
vr$set <- factor(vr$set, levels = rev(unique(vr$set)))
vr$method <- factor(vr$method, levels = c("CUPAC", "CUPED"))
b <- ggplot(vr, aes(100 * v, set, fill = method)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.7) +
  geom_text(aes(label = ifelse(v < 0.01, sprintf("%.2f%%", 100 * v), sprintf("%.1f%%", 100 * v))), position = position_dodge(width = 0.75),
            hjust = -0.15, size = 2.2, family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = c(CUPED = SLATE, CUPAC = NAVY), breaks = c("CUPED", "CUPAC")) +
  scale_x_continuous(limits = c(0, 40), expand = expansion(mult = c(0, 0))) +
  labs(x = "variance reduction (%)", y = NULL) + panel_title("Variance removed by covariates") +
  theme_brief(base_size = 8, grid = "x") + TT +
  theme(legend.position = "inside", legend.position.inside = c(0.98, 0.02),
        legend.justification = c(1, 0), legend.key.size = unit(0.6, "lines"))
save_side_by_side(list(a, b), c(1, 1.15), file.path(OUT, "real_adjust.png"), TEXTW, 2.45)

# 8 real data: uplift curves and top-20% capture ---------------------------------------
up <- RD$uplift$ipw
MODEL_LAB <- c(random = "Random", response = "Response model", t_learner = "T-learner",
               x_learner = "X-learner", dr_learner = "DR-learner", causal_forest = "Causal forest")
present <- intersect(names(MODEL_LAB), names(up$models))
cv <- do.call(rbind, lapply(present, function(k) {
  m <- up$models[[k]]; ate <- m$ate$estimate
  data.frame(model = MODEL_LAB[[k]], phi = c(0, num(m$curve$phi)),
             share = c(0, num(m$curve$uplift)) / ate)
}))
cv$model <- factor(cv$model, levels = MODEL_LAB[present])
COLS <- setNames(c("#9a9a9a", OCHRE, SLATE, TEAL, NAVY, BRIEF_PAL[["plum"]])[seq_along(present)],
                 MODEL_LAB[present])
LTY <- setNames(ifelse(MODEL_LAB[present] == "Random", "dashed", "solid"), MODEL_LAB[present])
a <- ggplot(cv, aes(100 * phi, 100 * share, colour = model, linetype = model)) +
  geom_vline(xintercept = c(10, 20), colour = "#cccccc", linewidth = 0.3) +
  geom_line(linewidth = 0.55) +
  scale_colour_manual(values = COLS) +
  scale_linetype_manual(values = LTY) +
  labs(x = "users targeted, ranked by score (%)", y = "share of total effect (%)") +
  panel_title("Uplift curves, held-out users (IPW)") +
  theme_brief(base_size = 8) + TT +
  theme(legend.position = "inside", legend.position.inside = c(0.98, 0.02),
        legend.justification = c(1, 0), legend.key.size = unit(0.6, "lines"),
        legend.text = element_text(size = rel(0.8)))
ag <- do.call(rbind, lapply(setdiff(present, "random"), function(k) {
  m <- up$models[[k]]$share_top_20
  data.frame(model = MODEL_LAB[[k]], v = m$estimate, lo = m$ci_low, hi = m$ci_high)
}))
ag$model <- factor(ag$model, levels = rev(MODEL_LAB[setdiff(present, "random")]))
b <- ggplot(ag, aes(100 * v, model)) +
  geom_vline(xintercept = 20, linetype = "dashed", colour = "#777777", linewidth = 0.35) +
  geom_errorbar(aes(xmin = 100 * lo, xmax = 100 * hi), width = 0.25, colour = NAVY,
                linewidth = 0.5, orientation = "y") +
  geom_point(colour = NAVY, size = 1.5) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * v)), vjust = -0.9, size = 2.3,
            family = BRIEF_FONT, colour = BRIEF_INK) +
  labs(x = "share of total effect in top 20% (95% CI)", y = NULL) +
  panel_title("Top 20% capture (random = 20%)") +
  theme_brief(base_size = 8, grid = "x") + TT
save_side_by_side(list(a, b), c(1.25, 1), file.path(OUT, "real_uplift.png"), TEXTW, 2.5)

cat("ok\n")
