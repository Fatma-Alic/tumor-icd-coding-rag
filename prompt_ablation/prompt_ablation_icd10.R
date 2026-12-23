#!/usr/bin/env Rscript

# ICD-10 prompt ablation. Each case is evaluated by every prompt and both LLMs.
# Requires lme4, emmeans and ggplot2. Run from the project folder with:
# Rscript prompt_ablation_icd10.R [input_dir] [output_dir] [bootstrap_replicates]
# End-to-end Exact match is primary. Invalid outputs count as failures.
# The validity flag also supports valid-only sensitivity analyses.
# Partial match GLMMs are retained as exploratory model-check outputs.

LLMS <- c("Llama-3.1-8B", "Llama-3.3-70B")
LLM_LABELS <- setNames(c("Llama 3.1 8B", "Llama 3.3 70B"), LLMS)
LLM_COLORS <- setNames(c("#0077AC", "#D85D08"), LLMS)
OUTCOMES <- c("correct", "partial_correct")
OUTCOME_LABELS <- setNames(c("Exact match", "Partial match"), OUTCOMES)
INSTRUCTIONS <- c("neutral", "emphasize", "constraint")
PRESENTATIONS <- c("candidate", "fewshot_last", "fewshot_system")
INSTRUCTION_LABELS <- setNames(c("Neutral", "Emphasized", "Constrained"), INSTRUCTIONS)
PRESENTATION_LABELS <- setNames(c("Zero-shot (candidate codes)", "Few-shot (target query)",
                                 "Few-shot (system instruction)"), PRESENTATIONS)
ORIGINAL_ID <- "10"
ORIGINAL_LABEL <- "Basic few-shot RAG"
MATCH_STATUS_LABELS <- c("Miss", "Partial match only", "Exact match")

# ICD-10 data quality analysis reported in RAG paper v2.docx (95% confidence limits).
ACCURACY_LIMIT_BANDS <- data.frame(lower = c(60, 81), upper = c(79, 94),
                                   fill = c("#D8F0E2", "#E2F3E9"))
ACCURACY_LIMIT_LEGEND <- paste("The green bands show the 95% confidence intervals for maximum attainable accuracy",
                              "from the ICD-10 data quality analysis.",
                              "The upper hatched band represents the Partial match limit (81-94%).",
                              "The lower solid band represents the Exact match limit (60-79%).")

llm_display_factor <- function(x) factor(x, levels = LLMS, labels = unname(LLM_LABELS))
wrap_presentation_labels <- function(x) sub(" (", "\n(", x, fixed = TRUE)

prompt_design <- function() {
  design <- expand.grid(
    instruction = INSTRUCTIONS, presentation = PRESENTATIONS,
    stringsAsFactors = FALSE
  )
  design$prompt_id <- as.character(c(9, 6, 3, 7, 4, 1, 8, 5, 2))
  design$prompt_variant <- with(design, paste(presentation, instruction, sep = "_"))
  instruction_labels <- setNames(c("Neutral", "Emphasized", "Constrained"), INSTRUCTIONS)
  presentation_labels <- setNames(
    c("Zero_Shot_Prompt_With_Candidates", "Few_Shot_Prompt", "System_Few_Shot_Prompt"),
    PRESENTATIONS
  )
  design$prompt <- paste(
    instruction_labels[design$instruction], presentation_labels[design$presentation],
    "Qwen3_Classifier_Predictions_ICD10", sep = "_"
  )
  rbind(data.frame(
    instruction = NA_character_, presentation = NA_character_,
    prompt_id = ORIGINAL_ID, prompt_variant = "original",
    prompt = "Qwen_Qwen3-Embedding-8B_classifier_predictions_2_ICD10_shots_questions_2"
  ), design)
}

read_export <- function(input_dir, filename, columns) {
  path <- file.path(input_dir, filename)
  if (!file.exists(path)) stop("Missing input file: ", path, call. = FALSE)
  data <- read.csv(path, sep = ";", colClasses = "character", check.names = FALSE,
                   fileEncoding = "UTF-8-BOM", fill = FALSE)
  if (anyDuplicated(names(data))) stop("Duplicate column names in ", filename)
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop(filename, " is missing: ", paste(missing, collapse = ", "))
  data[columns]
}

read_inputs <- function(input_dir, design) {
  mapping <- read_export(input_dir, "prompt_ids_ICD10.csv", c("prompt_id", "prompt"))
  if (anyDuplicated(mapping$prompt_id) || !setequal(mapping$prompt_id, design$prompt_id) ||
      !identical(mapping$prompt[match(design$prompt_id, mapping$prompt_id)], design$prompt)) {
    stop("Prompt replacement or ID mapping mismatch in prompt_ids_ICD10.csv.")
  }

  key <- c("case_id", "llm", "prompt_id")
  data <- read_export(input_dir, "glmm_data_ICD10.csv", c(key, OUTCOMES, "validity"))
  if (!nrow(data) || anyNA(data[key]) || any(!nzchar(trimws(data$case_id))) ||
      !setequal(data$llm, LLMS) || !setequal(data$prompt_id, design$prompt_id)) {
    stop("Expected nonempty case IDs, both ICD-10 LLMs, and all ten prompt IDs.")
  }
  if (anyDuplicated(data[key])) stop("Duplicate case_id / llm / prompt_id combination.")
  expected_rows <- length(unique(data$case_id)) * length(LLMS) * nrow(design)
  if (nrow(data) != expected_rows) stop("Incomplete case x LLM x prompt design.")
  if (!all(as.matrix(data[OUTCOMES]) %in% c("0", "1"))) {
    stop("Both match indicators must contain only 0 or 1, with no missing values.")
  }
  data[OUTCOMES] <- lapply(data[OUTCOMES], as.integer)
  if (any(data$correct > data$partial_correct)) stop("An Exact match must also be a Partial match.")
  if (!all(data$validity %in% c("valid", "invalid"))) stop("Validity must be 'valid' or 'invalid'.")
  if (any(as.matrix(data[data$validity == "invalid", OUTCOMES]) != 0L)) {
    stop("Invalid responses must be coded as failures for both end-to-end endpoints.")
  }

  prompt <- design[match(data$prompt_id, design$prompt_id), ]
  data$prompt_variant <- factor(prompt$prompt_variant, levels = design$prompt_variant)
  data$instruction <- factor(prompt$instruction, levels = INSTRUCTIONS)
  data$presentation <- factor(prompt$presentation, levels = PRESENTATIONS)
  data$llm <- factor(data$llm, levels = LLMS)
  data$case_id <- factor(data$case_id)
  data$case_llm <- interaction(data$case_id, data$llm, drop = TRUE)

  summary_columns <- c("n", "correct", "accuracy", "accuracy_ci_low", "accuracy_ci_high",
                       "partial_correct", "partial_accuracy", "partial_accuracy_ci_low",
                       "partial_accuracy_ci_high", "invalid", "invalid_rate")
  reference <- read_export(input_dir, "glmm_summary_ICD10.csv",
                           c("llm", "prompt_id", "prompt", summary_columns))
  list(data = data, reference = reference)
}

condition_scores <- function(data, design, reference = NULL) {
  conditions <- expand.grid(prompt_id = design$prompt_id, llm = LLMS, stringsAsFactors = FALSE)
  fields <- c("prompt_variant", "prompt", "instruction", "presentation")
  conditions <- cbind(conditions, design[match(conditions$prompt_id, design$prompt_id), fields])
  condition_key <- with(conditions, paste(llm, prompt_id))
  if (!is.null(reference)) {
    reference_key <- with(reference, paste(llm, prompt_id))
    if (anyDuplicated(reference_key) || !setequal(reference_key, condition_key)) {
      stop("glmm_summary_ICD10.csv must have one row for every LLM and prompt.")
    }
    reference <- reference[match(condition_key, reference_key), ]
    if (!identical(reference$prompt, conditions$prompt)) stop("Summary prompt labels differ from the mapping.")
  }
  cells <- cbind(conditions$llm, conditions$prompt_id)
  denominator <- table(data$llm, factor(data$prompt_id, levels = design$prompt_id))[cells]
  if (any(denominator == 0L)) stop("At least one prompt-LLM condition has no eligible responses.")

  do.call(rbind, lapply(OUTCOMES, function(outcome) {
    result <- conditions
    result$outcome <- outcome
    result$n_cases <- denominator
    counts <- tapply(data[[outcome]], list(data$llm, data$prompt_id), sum)
    result$n_correct <- counts[cbind(result$llm, result$prompt_id)]
    ci <- t(mapply(function(k, n) binom.test(k, n)$conf.int, result$n_correct, result$n_cases))
    rates <- cbind(result$n_correct / result$n_cases, ci)
    accuracy <- if (outcome == "correct") "accuracy" else "partial_accuracy"
    columns <- paste0(accuracy, c("", "_ci_low", "_ci_high"))
    if (!is.null(reference)) {
      exported_rates <- vapply(reference[columns], as.numeric, numeric(nrow(reference)))
      if (!isTRUE(all(result$n_cases == as.numeric(reference$n))) ||
          !isTRUE(all(result$n_correct == as.numeric(reference[[outcome]]))) ||
          !isTRUE(all(abs(rates - exported_rates) <= 0.000050001))) {
        stop("Counts, accuracies or Clopper-Pearson intervals disagree with the summary for ", outcome)
      }
    }
    result$accuracy_pct <- 100 * rates[, 1]
    result$ci_lower_pct <- 100 * rates[, 2]
    result$ci_upper_pct <- 100 * rates[, 3]
    result
  }))
}

validity_rates <- function(data, reference, design) {
  cells <- expand.grid(prompt_id = design$prompt_id, llm = LLMS, stringsAsFactors = FALSE)
  indices <- cbind(cells$llm, cells$prompt_id)
  invalid <- tapply(data$validity == "invalid", list(data$llm, data$prompt_id), sum)[indices]
  n_total <- table(data$llm, data$prompt_id)[indices]
  ref <- reference[match(with(cells, paste(llm, prompt_id)), with(reference, paste(llm, prompt_id))), ]
  if (!isTRUE(all(invalid == as.numeric(ref$invalid))) ||
      !isTRUE(all(abs(invalid / n_total - as.numeric(ref$invalid_rate)) <= 0.000050001))) {
    stop("Invalid counts or rates disagree with the supplied summary.")
  }
  ci <- 100 * t(mapply(function(k, n) binom.test(k, n)$conf.int, invalid, n_total))
  data.frame(cells, prompt_variant = design$prompt_variant[match(cells$prompt_id, design$prompt_id)],
             n_total = n_total, n_invalid = invalid, n_valid = n_total - invalid,
             invalid_pct = 100 * invalid / n_total, lower_pct = ci[, 1L], upper_pct = ci[, 2L])
}

paired_valid_comparisons <- function(data, comparisons, iterations) {
  counts <- lapply(OUTCOMES, function(v) xtabs(reformulate(c("case_id", "prompt_variant", "llm"), v), data))
  valid <- xtabs(I(validity == "valid") ~ case_id + prompt_variant + llm, data)
  keys <- comparisons[c("prompt_variant", "llm", "outcome", "prompt_id", "reference_prompt_id")]
  set.seed(20261113)
  result <- lapply(seq_len(nrow(keys)), function(i) {
    key <- keys[i, ]
    eligible <- valid[, key$prompt_variant, key$llm] == 1L & valid[, "original", key$llm] == 1L
    scores <- counts[[match(key$outcome, OUTCOMES)]]
    delta <- (scores[, key$prompt_variant, key$llm] - scores[, "original", key$llm])[eligible]
    n <- length(delta)
    lost <- sum(delta == -1L)
    gained <- sum(delta == 1L)
    if (n == 0L) stop("A valid-pair contrast has no eligible diagnoses.")
    draws <- rmultinom(iterations, n, c(lost, n - lost - gained, gained))
    ci <- quantile(100 * (draws[3L, ] - draws[1L, ]) / n, c(0.025, 0.975), names = FALSE)
    p <- if (lost + gained == 0L) 1 else binom.test(gained, lost + gained)$p.value
    data.frame(key, n_cases = n, n_excluded_either_invalid = sum(!eligible), gained = gained, lost = lost,
               delta_pp = 100 * mean(delta), pointwise_lower_pp = ci[1L], pointwise_upper_pp = ci[2L],
               p_mcnemar_exact = p)
  })
  result <- do.call(rbind, result)
  result$p_holm_within_outcome <- ave(result$p_mcnemar_exact, result$outcome,
                                      FUN = function(p) p.adjust(p, method = "holm"))
  result
}

paired_results <- function(data, design, iterations) {
  # Rows are aligned by case ID from the validated complete design.
  outcomes <- lapply(OUTCOMES, function(outcome) {
    xtabs(reformulate(c("case_id", "prompt_variant", "llm"), outcome), data = data)
  })
  pairs <- expand.grid(
    prompt_variant = design$prompt_variant[-1], llm = LLMS, outcome = OUTCOMES,
    stringsAsFactors = FALSE
  )
  differences <- vapply(seq_len(nrow(pairs)), function(i) {
    scores <- outcomes[[match(pairs$outcome[i], OUTCOMES)]]
    llm <- pairs$llm[i]
    scores[, pairs$prompt_variant[i], llm] - scores[, "original", llm]
  }, numeric(nlevels(data$case_id)))
  exact <- pairs$outcome == "correct"
  partial <- pairs$outcome == "partial_correct"
  # The difference in gains equals the paired decrease in the partial-only rate.
  gap <- differences[, exact, drop = FALSE] - differences[, partial, drop = FALSE]
  stopifnot(all(gap %in% c(-1L, 0L, 1L)))
  effects <- cbind(differences, gap)

  # Shared multinomial weights resample whole cases across prompts, LLMs and outcomes.
  set.seed(20261112)
  n_cases <- nrow(differences)
  draws <- matrix(NA_real_, nrow = ncol(effects), ncol = iterations)
  for (start in seq.int(1L, iterations, by = 250L)) {
    cols <- start:min(start + 249L, iterations)
    weights <- rmultinom(length(cols), size = n_cases, prob = rep(1, n_cases))
    draws[, cols] <- crossprod(effects, weights) / n_cases
  }
  ci <- t(apply(draws, 1, quantile, probs = c(0.025, 0.975), names = FALSE))
  pairs$prompt_id <- design$prompt_id[match(pairs$prompt_variant, design$prompt_variant)]
  pairs$reference_prompt_id <- ORIGINAL_ID
  pairs$n_cases <- n_cases
  pairs$gained <- colSums(differences == 1L)
  pairs$lost <- colSums(differences == -1L)
  pairs$delta_pp <- 100 * colMeans(differences)
  pairs$pointwise_lower_pp <- 100 * ci[seq_len(nrow(pairs)), 1]
  pairs$pointwise_upper_pp <- 100 * ci[seq_len(nrow(pairs)), 2]
  mcnemar_exact <- function(gained, lost) {
    if (gained + lost == 0L) return(1)
    binom.test(gained, gained + lost, p = 0.5)$p.value
  }
  pairs$p_mcnemar_exact <- mapply(mcnemar_exact, pairs$gained, pairs$lost)
  # Holm correction across 9 x 2 comparisons within each endpoint.
  pairs$p_holm_within_outcome <- ave(pairs$p_mcnemar_exact, pairs$outcome,
                                     FUN = function(p) p.adjust(p, method = "holm"))

  gap_rows <- nrow(pairs) + seq_len(ncol(gap))
  endpoint_gap <- pairs[exact, c("prompt_variant", "llm", "prompt_id", "reference_prompt_id", "n_cases")]
  endpoint_gap$exact_delta_pp <- pairs$delta_pp[exact]
  endpoint_gap$partial_delta_pp <- pairs$delta_pp[partial]
  endpoint_gap$endpoint_gap_pp <- 100 * colMeans(gap)
  endpoint_gap$pointwise_lower_pp <- 100 * ci[gap_rows, 1]
  endpoint_gap$pointwise_upper_pp <- 100 * ci[gap_rows, 2]
  endpoint_gap$left_partial_only <- colSums(gap == 1L)
  endpoint_gap$entered_partial_only <- colSums(gap == -1L)
  endpoint_gap$p_mcnemar_exact <- mapply(mcnemar_exact, endpoint_gap$left_partial_only,
                                        endpoint_gap$entered_partial_only)
  endpoint_gap$p_holm_all_contrasts <- p.adjust(endpoint_gap$p_mcnemar_exact, method = "holm")

  status <- outcomes[[1L]] + outcomes[[2L]]
  transitions <- do.call(rbind, lapply(seq_len(nrow(endpoint_gap)), function(i) {
    llm <- endpoint_gap$llm[i]
    variant <- endpoint_gap$prompt_variant[i]
    tab <- table(original = factor(status[, "original", llm], levels = 0:2, labels = MATCH_STATUS_LABELS),
                 variant = factor(status[, variant, llm], levels = 0:2, labels = MATCH_STATUS_LABELS))
    data.frame(prompt_variant = variant, llm = llm, as.data.frame(tab, responseName = "cases"))
  }))

  prompt_pairs <- combn(design$prompt_variant, 2L)
  agreement <- expand.grid(pair_index = seq_len(ncol(prompt_pairs)), llm = LLMS,
                           stringsAsFactors = FALSE)
  agreement$prompt_a <- prompt_pairs[1, agreement$pair_index]
  agreement$prompt_b <- prompt_pairs[2, agreement$pair_index]
  identical_outcomes <- vapply(seq_len(nrow(agreement)), function(i) {
    all(vapply(outcomes, function(scores) {
      llm <- agreement$llm[i]
      all(scores[, agreement$prompt_a[i], llm] == scores[, agreement$prompt_b[i], llm])
    }, logical(1)))
  }, logical(1))
  agreement <- agreement[identical_outcomes, c("llm", "prompt_a", "prompt_b")]
  agreement$prompt_id_a <- design$prompt_id[match(agreement$prompt_a, design$prompt_variant)]
  agreement$prompt_id_b <- design$prompt_id[match(agreement$prompt_b, design$prompt_variant)]
  list(comparisons = pairs, endpoint_gap = endpoint_gap, transitions = transitions,
       identical_outcomes = agreement)
}

condition_plot_data <- function(scores) {
  design <- prompt_design()
  prompts <- data.frame(
    variant = design$prompt_variant,
    group = ifelse(is.na(design$presentation), ORIGINAL_LABEL, PRESENTATION_LABELS[design$presentation]),
    instruction = ifelse(is.na(design$instruction), "", INSTRUCTION_LABELS[design$instruction])
  )
  series <- data.frame(
    llm = rep(LLMS, each = length(OUTCOMES)),
    outcome = rep(OUTCOMES, times = length(LLMS)),
    hatched = rep(c(FALSE, TRUE), times = length(LLMS))
  )
  series$color <- unname(LLM_COLORS[series$llm])
  series$label <- with(series, paste(LLM_LABELS[llm], OUTCOME_LABELS[outcome], sep = " / "))
  keys <- c("prompt_variant", "llm", "outcome")
  estimates <- c("accuracy_pct", "ci_lower_pct", "ci_upper_pct")
  missing <- setdiff(c(keys, estimates), names(scores))
  if (length(missing)) stop("Missing CSV columns: ", paste(missing, collapse = ", "), call. = FALSE)
  if (anyDuplicated(names(scores))) stop("Duplicate CSV column names.", call. = FALSE)

  # Match by identifiers so the plot order is independent of CSV row order.
  bars <- expand.grid(series_index = seq_len(nrow(series)), prompt_index = seq_len(nrow(prompts)))
  expected <- with(bars, paste(prompts$variant[prompt_index], series$llm[series_index],
                               series$outcome[series_index]))
  observed <- with(scores, paste(prompt_variant, llm, outcome))
  if (anyNA(scores[keys]) || anyDuplicated(observed) || !setequal(expected, observed)) {
    stop("Expected one score per prompt variant, Llama model and match type in the ICD-10 design.",
         call. = FALSE)
  }
  scores <- scores[match(expected, observed), estimates]
  values <- as.matrix(scores)
  if (!is.numeric(values) || any(!is.finite(values) | values < 0 | values > 100) ||
      any(scores$ci_lower_pct > scores$accuracy_pct | scores$accuracy_pct > scores$ci_upper_pct)) {
    stop("Expected percentages in [0, 100] and a confidence interval containing each score.", call. = FALSE)
  }
  list(bars = cbind(bars, scores), prompts = prompts, series = series)
}

draw_rectangles <- function(left, bottom, right, top, colors, hatched) {
  rect(left, bottom, right, top, col = colors, border = "#333333", lwd = 0.65)
  rect(left[hatched], bottom[hatched], right[hatched], top[hatched],
       density = 25, angle = 45, col = grDevices::adjustcolor("white", alpha.f = 0.64),
       border = NA, lwd = 0.66)
}

draw_condition_bars <- function(data, show_ci, region = c(0, 1, 0, 1), text_scale = 1,
                                center_title = FALSE) {
  bars <- data$bars
  prompts <- data$prompts
  series <- data$series
  split <- region[3L] + 0.105 * (region[4L] - region[3L])

  gap <- 0.40 * (match(prompts$group, unique(prompts$group)) - 1)
  centers <- seq_len(nrow(prompts)) + gap
  bar_width <- 0.207
  offsets <- (seq_len(nrow(series)) - (nrow(series) + 1) / 2) * 0.224
  x <- centers[bars$prompt_index] + offsets[bars$series_index]
  y <- bars$accuracy_pct
  xlim <- range(centers) + c(-0.52, 0.52)
  ticks <- seq(0, 100, by = 20)

  par(fig = c(region[1:2], split, region[4L]), mar = c(4.45, 4.2, 3.1, 1.05),
      family = "sans", xaxs = "i", yaxs = "i",
      mgp = c(2.35, 0.60, 0), tcl = -0.21, col.axis = "#393939")
  plot.new()
  plot.window(xlim = xlim, ylim = c(0, 105))
  if (show_ci) {
    bands <- ACCURACY_LIMIT_BANDS
    rect(xlim[1L], bands$lower, xlim[2L], bands$upper, col = bands$fill, border = NA)
    rect(xlim[1L], bands$lower[2L], xlim[2L], bands$upper[2L], density = 22,
         angle = 45, col = "#92BBA6", border = NA, lwd = 0.65)
  }
  abline(h = ticks[-1], lty = 3, lwd = 0.8, col = "#D6D6D6")
  draw_rectangles(x - bar_width / 2, rep(0, length(x)), x + bar_width / 2, y,
                  series$color[bars$series_index], series$hatched[bars$series_index])

  label_height <- y
  if (show_ci) {
    cap <- bar_width * 0.26
    lower <- bars$ci_lower_pct
    upper <- bars$ci_upper_pct
    segments(x, lower, x, upper, col = "#222222", lwd = 1.0)
    segments(x - cap, lower, x + cap, lower, col = "#222222", lwd = 1.0)
    segments(x - cap, upper, x + cap, upper, col = "#222222", lwd = 1.0)
    label_height <- upper
  }
  text(x, label_height + 1.1, sprintf("%.1f", y), pos = 3, offset = 0.05, cex = 0.76)

  axis(2, at = ticks, las = 1, cex.axis = 0.82 * text_scale, col = "#515151")
  axis(1, at = centers, labels = prompts$instruction, tick = FALSE,
       cex.axis = 0.82 * text_scale, gap.axis = 0)
  segments(xlim[1], 0, xlim[2], 0, col = "#515151")
  group_centers <- vapply(unique(prompts$group), function(group) mean(centers[prompts$group == group]), 0)
  group_labels <- strsplit(wrap_presentation_labels(names(group_centers)), "\n", fixed = TRUE)
  mtext(vapply(group_labels, `[`, character(1L), 1L), side = 1, at = group_centers,
        line = 1.83, font = 2, cex = 0.86 * text_scale)
  second_line <- lengths(group_labels) == 2L
  mtext(vapply(group_labels[second_line], `[`, character(1L), 2L), side = 1,
        at = group_centers[second_line], line = 2.9, cex = 0.83 * text_scale)
  title(ylab = "Accuracy (%)", cex.lab = text_scale)
  if (center_title) {
    # Move the title's reference frame horizontally while preserving its height.
    frame <- par("plt")
    offset <- graphics::grconvertX(0.5, from = "ndc", to = "nfc") - mean(frame[1:2])
    par(plt = frame + c(offset, offset, 0, 0))
  }
  title(main = "Prompt ablation for ICD-10 coding", cex.main = 1.30 * text_scale)
  if (center_title) par(plt = frame)

  par(fig = c(region[1:2], region[3L], split), mar = c(0, 4.2, 0, 1.05), new = TRUE)
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(0, 1))
  rect(0, 0.22, 1, 0.88, col = "#FBFBFB", border = "#CDCDCD", lwd = 0.8, xpd = NA)
  swatch <- seq(0.036, 0.77, length.out = nrow(series))
  draw_rectangles(swatch, rep(0.43, nrow(series)), swatch + 0.017, rep(0.67, nrow(series)),
                  series$color, series$hatched)
  text(swatch + 0.024, 0.55, series$label, adj = c(0, 0.5), cex = 0.87 * text_scale)
}

plot_condition_scores <- function(conditions, output_dir) {
  data <- condition_plot_data(conditions)
  save_png <- function(filename, show_ci) {
    grDevices::png(file.path(output_dir, filename), width = 15, height = 5.9,
                   units = "in", res = 300, bg = "white")
    on.exit(grDevices::dev.off())
    draw_condition_bars(data, show_ci)
  }
  save_png("condition_scores_bars.png", FALSE)
  save_png("condition_scores_bars_ci.png", TRUE)
  invisible(data)
}

prompt_contrast_layout <- function() {
  design <- subset(prompt_design(), prompt_id != ORIGINAL_ID)
  groups <- match(design$presentation, PRESENTATIONS)
  row_y <- rev(seq_len(nrow(design))) + 0.28 * (length(PRESENTATIONS) - groups)
  boundaries <- which(diff(groups) != 0)
  labels <- paste(PRESENTATION_LABELS[design$presentation],
                  tolower(INSTRUCTION_LABELS[design$instruction]), sep = " / ")
  list(variants = design$prompt_variant, row_y = row_y, labels = labels,
       presentation = design$presentation, instruction = design$instruction,
       dividers = (row_y[boundaries] + row_y[boundaries + 1L]) / 2,
       ylim = range(row_y) + c(-0.58, 0.58))
}

paired_plot_data <- function(paired) {
  layout <- prompt_contrast_layout()
  scores <- paired[paired$outcome %in% OUTCOMES, ]
  expected <- expand.grid(prompt_variant = layout$variants, llm = LLMS, outcome = OUTCOMES)
  row_key <- function(data) with(data, paste(prompt_variant, llm, outcome))
  if (anyDuplicated(row_key(scores)) || !setequal(row_key(scores), row_key(expected))) {
    stop("Expected one paired comparison per prompt, LLM and plotted outcome.")
  }
  score_range <- range(0, scores$pointwise_lower_pp, scores$pointwise_upper_pp, scores$delta_pp)
  xlim <- c(floor(score_range[1] - 1), ceiling(score_range[2] + 1))
  ticks <- pretty(xlim, n = 8)
  ticks <- ticks[ticks >= xlim[1] & ticks <= xlim[2]]

  offset <- setNames(c(0.19, -0.19), OUTCOMES)
  scores$y <- layout$row_y[match(scores$prompt_variant, layout$variants)] + offset[scores$outcome]
  scores$llm <- llm_display_factor(scores$llm)
  scores$outcome <- factor(scores$outcome, levels = OUTCOMES)
  c(layout, list(scores = scores, xlim = xlim, ticks = ticks,
       title = "Paired accuracy differences for ICD-10 coding",
       x_label = paste0("Accuracy difference vs ", ORIGINAL_LABEL, " (percentage points)")))
}

prompt_plot_theme <- function() {
  ggplot2::theme_minimal(base_size = 11, base_family = "sans") +
  ggplot2::theme(
    panel.grid.major.x = ggplot2::element_line(colour = "#D5D5D5", linewidth = 0.33, linetype = "dotted"),
    panel.grid.major.y = ggplot2::element_blank(),
    panel.grid.minor = ggplot2::element_blank(),
    panel.spacing.x = grid::unit(1.55, "lines"),
    strip.text = ggplot2::element_text(face = "bold", size = 11, margin = ggplot2::margin(b = 8)),
    axis.line.x = ggplot2::element_line(colour = "#515151", linewidth = 0.4),
    axis.ticks.x = ggplot2::element_line(colour = "#515151", linewidth = 0.4),
    axis.ticks.length.x = grid::unit(3, "pt"),
    axis.text = ggplot2::element_text(colour = "#252525", size = 10),
    axis.text.y = ggplot2::element_text(margin = ggplot2::margin(r = 8)),
    axis.title.x = ggplot2::element_text(margin = ggplot2::margin(t = 8)),
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.box.background = ggplot2::element_rect(colour = "#CDCDCD", fill = "#FBFBFB", linewidth = 0.35),
    legend.box.margin = ggplot2::margin(3, 10, 3, 10),
    legend.spacing.x = grid::unit(9, "pt"),
    legend.title = ggplot2::element_text(face = "bold", size = 10),
    legend.text = ggplot2::element_text(size = 10),
    plot.title = ggplot2::element_text(face = "bold", size = 17, hjust = 0.5, margin = ggplot2::margin(b = 9)),
    plot.title.position = "plot",
    plot.margin = ggplot2::margin(11, 15, 10, 12)
  )
}

forest_facet_border <- function() {
  ggplot2::theme(panel.border = ggplot2::element_rect(colour = "black", fill = NA, linewidth = 0.55),
                 axis.line.x = ggplot2::element_blank())
}

save_prompt_tiff <- function(plot, path, height = 6.1, draw = print) {
  grDevices::tiff(path, width = 13.5, height = height, units = "in", res = 600,
                   compression = "lzw", bg = "white")
  on.exit(grDevices::dev.off())
  draw(plot)
}

save_prompt_formats <- function(plot, path, height = 6.1, draw = print) {
  save_prompt_tiff(plot, path, height = height, draw = draw)
  svg_path <- paste0(tools::file_path_sans_ext(path), ".svg")
  grDevices::svg(svg_path, width = 13.5, height = height, bg = "white")
  on.exit(grDevices::dev.off())
  draw(plot)
}

draw_paired_forest <- function(plot, text_scale = 1, center_title = FALSE) {
  plot <- plot + ggplot2::theme(
    plot.title = ggplot2::element_text(size = 17 * text_scale),
    plot.subtitle = ggplot2::element_text(size = 11 * text_scale, hjust = if (center_title) 0.5 else 0),
    strip.text = ggplot2::element_text(size = 11 * text_scale),
    axis.text.x = ggplot2::element_text(size = 10 * text_scale),
    axis.title.x = ggplot2::element_text(size = 11 * text_scale),
    legend.text = ggplot2::element_text(size = 10 * text_scale)
  )
  forest <- ggplot2::ggplotGrob(plot)
  first_panel <- forest$layout[forest$layout$name == "panel-1-1", ]
  strip <- forest$layout[forest$layout$name == "strip-t-1-1", ]

  layout <- prompt_contrast_layout()
  rows <- split(layout$row_y, factor(layout$presentation, levels = PRESENTATIONS))
  y <- function(value) grid::unit((value - layout$ylim[1L]) / diff(layout$ylim), "npc")
  presentation <- grid::textGrob(wrap_presentation_labels(PRESENTATION_LABELS),
    x = 0, y = y(vapply(rows, mean, numeric(1L))), just = "left",
    gp = grid::gpar(fontfamily = "sans", fontsize = 10 * text_scale, fontface = "bold", lineheight = 1.15))
  instruction <- grid::textGrob(INSTRUCTION_LABELS[layout$instruction],
    x = 0, y = y(layout$row_y), just = "left",
    gp = grid::gpar(fontfamily = "sans", fontsize = 10 * text_scale))
  heading <- function(label) grid::textGrob(label, x = 0, y = grid::unit(0.5, "npc") + grid::unit(4, "pt"),
    just = "left", gp = grid::gpar(fontfamily = "sans", fontface = "bold", fontsize = 11 * text_scale))
  presentation_heading <- heading("Presentation")
  instruction_heading <- heading("Instruction")
  widths <- grid::unit.c(
    max(grid::grobWidth(presentation), grid::grobWidth(presentation_heading)) + grid::unit(25, "pt"),
    max(grid::grobWidth(instruction), grid::grobWidth(instruction_heading)) + grid::unit(14, "pt")
  )
  forest <- gtable::gtable_add_cols(forest, widths, pos = first_panel$l - 1L)

  lower <- y(vapply(rows, min, numeric(1L)) - 0.43)
  upper <- y(vapply(rows, max, numeric(1L)) + 0.43)
  right <- grid::unit(1, "npc") - grid::unit(10, "pt")
  left <- right - grid::unit(5, "pt")
  brackets <- grid::grobTree(
    grid::segmentsGrob(right, lower, right, upper),
    grid::segmentsGrob(left, lower, right, lower),
    grid::segmentsGrob(left, upper, right, upper),
    gp = grid::gpar(col = "#777777", lwd = 0.8)
  )
  separators <- grid::segmentsGrob(0, y(layout$dividers), 1, y(layout$dividers),
                                   gp = grid::gpar(col = "#E7E7E7", lwd = 1.05))
  forest <- gtable::gtable_add_grob(forest, list(separators, brackets, presentation, instruction),
    t = first_panel$t, b = first_panel$b, l = first_panel$l + c(0L, 0L, 0L, 1L),
    r = first_panel$l + c(1L, 0L, 0L, 1L), name = c("row-dividers", "group-brackets", "presentation", "instruction"))
  forest <- gtable::gtable_add_grob(forest, list(presentation_heading, instruction_heading),
    t = strip$t, b = strip$b, l = first_panel$l + 0:1, name = c("presentation-heading", "instruction-heading"))
  if (center_title) {
    headings <- forest$layout$name %in% c("title", "subtitle")
    forest$layout$l[headings] <- 1L
    forest$layout$r[headings] <- length(forest$widths)
  }
  grid::grid.draw(forest)
}

plot_paired_differences_ggplot <- function(paired, path, valid_only = FALSE) {
  data <- paired_plot_data(paired)
  model_colors <- setNames(unname(LLM_COLORS), unname(LLM_LABELS))
  plot <- ggplot2::ggplot(data$scores, ggplot2::aes(delta_pp, y, colour = llm)) +
    ggplot2::geom_hline(yintercept = data$dividers, colour = "#E7E7E7", linewidth = 0.42) +
    ggplot2::geom_vline(xintercept = 0, colour = "#616161", linewidth = 0.48, linetype = "dashed") +
    ggplot2::geom_segment(ggplot2::aes(x = pointwise_lower_pp, xend = pointwise_upper_pp, yend = y),
                          linewidth = 0.60, lineend = "round", show.legend = FALSE) +
    ggplot2::geom_point(ggplot2::aes(shape = outcome), size = 2.9, stroke = 0.8, fill = "white") +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1, scales = "fixed") +
    ggplot2::scale_x_continuous(breaks = data$ticks, limits = data$xlim, expand = c(0, 0)) +
    ggplot2::scale_y_continuous(breaks = NULL, limits = data$ylim, expand = c(0, 0)) +
    ggplot2::scale_colour_manual(values = model_colors, guide = "none") +
    ggplot2::scale_shape_manual(name = NULL, values = setNames(c(19, 23), OUTCOMES),
                                 breaks = OUTCOMES, labels = OUTCOME_LABELS) +
    ggplot2::guides(shape = ggplot2::guide_legend(override.aes = list(colour = "#303030"))) +
    ggplot2::labs(title = data$title, x = data$x_label, y = NULL,
                  subtitle = if (valid_only) "Diagnoses with valid responses under both prompts" else NULL) +
    prompt_plot_theme() + forest_facet_border()
  if (valid_only) {
    save_prompt_formats(plot, path, draw = function(p) draw_paired_forest(p, text_scale = 1.10,
                                                                         center_title = TRUE))
  } else {
    save_prompt_tiff(plot, path, draw = draw_paired_forest)
  }
  invisible(plot)
}

save_manuscript_figure <- function(bars, paired_plot, output_dir) {
  # Draw both plots directly on each device so the SVG contains vector graphics.
  draw <- function() {
    on.exit(grDevices::dev.off())
    draw_condition_bars(bars, show_ci = TRUE, region = c(0.016, 0.984, 0.543, 0.995),
                        text_scale = 1.10, center_title = TRUE)
    grid::pushViewport(grid::viewport(x = 0.5, y = 0.258, width = 0.976, height = 0.502))
    draw_paired_forest(paired_plot, text_scale = 1.10, center_title = TRUE)
    grid::popViewport()
  }
  basename <- file.path(output_dir, "icd10_prompt_ablation")
  grDevices::tiff(paste0(basename, ".tiff"), width = 13, height = 11.6, units = "in",
                  res = 600, compression = "lzw", bg = "white", pointsize = 13)
  draw()
  grDevices::svg(paste0(basename, ".svg"), width = 13, height = 11.6, bg = "white", pointsize = 13)
  draw()
}

glmm_forest <- function(data, layout, columns, title, x, subtitle, limits,
                        model_comparison = FALSE, odds_ratio = FALSE) {
  data$llm <- llm_display_factor(data$llm)
  data$effect <- data[[columns[1L]]]
  data$lower <- data[[columns[2L]]]
  data$upper <- data[[columns[3L]]]
  data$y <- data$row_y
  colors <- c(A_prompt_by_llm = "#0077AC", B_factorial = "#0077AC", A_nested_sensitivity = "#D85D08")
  symbols <- c(A_prompt_by_llm = 19, B_factorial = 19, A_nested_sensitivity = 18)
  model_labels <- c(A_prompt_by_llm = "Case intercept", A_nested_sensitivity = "Case and case-by-LLM intercepts")
  if (model_comparison) {
    offset <- c(A_prompt_by_llm = 0.18, A_nested_sensitivity = -0.18)
    data$y <- data$y + offset[data$model]
  }
  null <- if (odds_ratio) 1 else 0
  x_scale <- if (odds_ratio) {
    ggplot2::scale_x_log10(limits = limits, expand = c(0, 0),
                          breaks = sort(as.vector(outer(c(1, 2, 5), 10^(-6:6)))))
  } else {
    ggplot2::scale_x_continuous(limits = limits, expand = c(0, 0), breaks = pretty(limits, n = 9))
  }
  plot <- ggplot2::ggplot(data, ggplot2::aes(x = effect, y = y, colour = model)) +
    ggplot2::geom_hline(yintercept = layout$dividers, colour = "#E7E7E7", linewidth = 0.42) +
    ggplot2::geom_vline(xintercept = null, colour = "#616161", linewidth = 0.48, linetype = "dashed") +
    ggplot2::geom_segment(ggplot2::aes(x = lower, xend = upper, yend = y),
                          linewidth = 0.60, alpha = 0.76, lineend = "round", show.legend = FALSE) +
    ggplot2::geom_point(ggplot2::aes(shape = model), size = 2.35) +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1L) +
    x_scale +
    ggplot2::scale_y_continuous(breaks = rev(layout$row_y), labels = rev(layout$labels),
                                limits = layout$ylim, expand = c(0, 0)) +
    ggplot2::labs(title = title, subtitle = subtitle, x = x, y = NULL) +
    prompt_plot_theme() + forest_facet_border() +
    ggplot2::theme(strip.text.y = ggplot2::element_text(angle = 0),
                   panel.spacing.y = grid::unit(0.95, "lines"),
                   plot.subtitle = ggplot2::element_text(hjust = 0.5, margin = ggplot2::margin(b = 9)))
  if (!model_comparison) return(plot + ggplot2::scale_colour_manual(values = colors) +
                                 ggplot2::theme(legend.position = "none"))
  plot +
    ggplot2::scale_colour_manual(name = NULL, values = colors, breaks = names(model_labels),
                                  labels = unname(model_labels)) +
    ggplot2::scale_shape_manual(name = NULL, values = symbols, breaks = names(model_labels),
                                 labels = unname(model_labels))
}

glmm_factorial_profile <- function(probabilities, marginal, outcome, context) {
  design <- subset(prompt_design(), prompt_id != ORIGINAL_ID)
  scores <- subset(probabilities, model == "B_factorial")
  expected <- expand.grid(prompt_variant = design$prompt_variant, llm = LLMS, outcome = outcome)
  key <- function(data) with(data, paste(prompt_variant, llm, outcome))
  if (anyDuplicated(key(scores)) || !setequal(key(scores), key(expected))) {
    stop("Expected one model B prediction per instruction, presentation, LLM and endpoint.")
  }
  variant <- match(scores$prompt_variant, design$prompt_variant)
  scores$llm <- llm_display_factor(scores$llm)
  scores$instruction <- factor(design$instruction[variant], levels = INSTRUCTIONS, labels = INSTRUCTION_LABELS)
  scores$presentation <- factor(design$presentation[variant], levels = PRESENTATIONS, labels = PRESENTATION_LABELS)
  scores$probability <- if (marginal) scores$predicted_pct_marginal else scores$predicted_pct_re_zero
  scores$lower <- if (marginal) scores$marginal_lower_pct else scores$lower_pct
  scores$upper <- if (marginal) scores$marginal_upper_pct else scores$upper_pct
  subtitle <- if (marginal) "Population-averaged predictions" else "Conditional predictions"
  dodge <- ggplot2::position_dodge(width = 0.30)
  ggplot2::ggplot(scores, ggplot2::aes(x = instruction, y = probability, colour = presentation, group = presentation)) +
    ggplot2::geom_line(position = dodge, linewidth = 0.60, show.legend = FALSE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lower, ymax = upper), position = dodge,
                           width = 0.075, linewidth = 0.55, show.legend = FALSE) +
    ggplot2::geom_point(ggplot2::aes(shape = presentation), position = dodge, size = 2.8) +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1L) +
    ggplot2::scale_colour_manual(name = NULL, values = c("#0077AC", "#D85D08", "#575A73")) +
    ggplot2::scale_shape_manual(name = NULL, values = c(19, 18, 15)) +
    ggplot2::scale_y_continuous(limits = c(0, 100), breaks = seq(0, 100, by = 20),
                                expand = ggplot2::expansion(mult = c(0, 0.035))) +
    ggplot2::labs(title = paste("Model B profiles", OUTCOME_LABELS[[outcome]], sep = " | "),
                  subtitle = paste(context, subtitle, sep = " | "),
                  x = "Instruction", y = "Predicted accuracy (%)") +
    prompt_plot_theme() +
    ggplot2::theme(
      panel.grid.major.x = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_line(colour = "#D5D5D5", linewidth = 0.33, linetype = "dotted"),
      strip.text.y = ggplot2::element_text(angle = 0),
      panel.spacing.y = grid::unit(0.95, "lines"),
      plot.subtitle = ggplot2::element_text(hjust = 0.5, margin = ggplot2::margin(b = 9))
    )
}

factorial_contrast_key <- function(data) with(data, paste(factor, stratum, contrast))

label_contrasts <- function(contrast, labels, separator = " vs ") {
  vapply(strsplit(as.character(contrast), " - ", fixed = TRUE), function(pair) {
    paste(unname(labels[pair]), collapse = separator)
  }, character(1L), USE.NAMES = FALSE)
}

factorial_contrast_layout <- function() {
  instruction <- expand.grid(contrast = c("emphasize - neutral", "constraint - neutral"),
                              stratum = PRESENTATIONS, stringsAsFactors = FALSE)
  presentation <- expand.grid(contrast = c("fewshot_last - candidate", "fewshot_system - candidate",
                                            "fewshot_system - fewshot_last"),
                               stratum = INSTRUCTIONS, stringsAsFactors = FALSE)
  factorial_rows <- rbind(data.frame(factor = "instruction", instruction),
                          data.frame(factor = "presentation", presentation))
  labels <- c(
    paste(PRESENTATION_LABELS[instruction$stratum],
          label_contrasts(instruction$contrast, INSTRUCTION_LABELS), sep = " / "),
    paste(INSTRUCTION_LABELS[presentation$stratum],
          label_contrasts(presentation$contrast, PRESENTATION_LABELS), sep = " / ")
  )
  groups <- match(factorial_rows$stratum, unique(factorial_rows$stratum))
  y <- rev(seq_len(nrow(factorial_rows))) + 0.24 * (max(groups) - groups)
  boundaries <- which(diff(groups) != 0)
  list(row_y = y, labels = labels, ylim = range(y) + c(-0.55, 0.55),
       dividers = (y[boundaries] + y[boundaries + 1L]) / 2, rows = factorial_rows)
}

plot_glmm_results <- function(comparisons, factorial, probabilities, output_dir, outcome,
                              primary_model = "A_prompt_by_llm", context = "End-to-end accuracy") {
  layout <- prompt_contrast_layout()
  models <- c("A_prompt_by_llm", "A_nested_sensitivity")
  expected <- expand.grid(contrast = paste(layout$variants, "- original"), llm = LLMS,
                          model = models, outcome = outcome)
  key <- function(data) with(data, paste(contrast, llm, model, outcome))
  if (anyDuplicated(key(comparisons)) || !setequal(key(comparisons), key(expected))) {
    stop("Expected one reference contrast per prompt, LLM, endpoint and model A specification.")
  }
  comparisons$row_y <- layout$row_y[match(comparisons$contrast, paste(layout$variants, "- original"))]
  primary <- subset(comparisons, model == primary_model)

  factorial_layout <- factorial_contrast_layout()
  factorial_rows <- factorial_layout$rows
  expected_factorial <- merge(factorial_rows, expand.grid(llm = LLMS, outcome = outcome), by = NULL)
  key <- function(data) with(data, paste(factorial_contrast_key(data), llm, outcome))
  if (anyDuplicated(key(factorial)) || !setequal(key(factorial), key(expected_factorial))) {
    stop("Expected the factorial contrasts for the selected endpoint in both LLMs.")
  }
  factorial$row_y <- factorial_layout$row_y[match(factorial_contrast_key(factorial),
                                                      factorial_contrast_key(factorial_rows))]

  scales <- list(
    conditional = c("delta_model_pp", "pp_lower", "pp_upper"),
    marginal = c("delta_marginal_pp", "marginal_pp_lower", "marginal_pp_upper"),
    or = c("odds_ratio", "or_lower", "or_upper")
  )
  for (scale in names(scales)) {
    columns <- scales[[scale]]
    odds <- scale == "or"
    x <- if (odds) "Conditional odds ratio (log scale)" else "Accuracy difference (percentage points)"
    subtitle <- switch(scale, marginal = "Population-averaged estimates", conditional = "Conditional estimates",
                       or = "Conditional odds ratios")
    axis_limits <- function(d) {
      values <- unlist(d[columns])
      if (any(!is.finite(values)) || (odds && any(values <= 0))) stop("Invalid GLMM estimates or intervals.")
      if (odds) return(range(1, values) * c(0.92, 1.09))
      limits <- range(0, values)
      limits + c(-1, 1) * max(diff(limits) * 0.06, 0.001)
    }
    a_limits <- axis_limits(comparisons)
    target <- OUTCOME_LABELS[[outcome]]
    primary_label <- if (primary_model == "A_nested_sensitivity") "Model A with case-by-LLM intercept" else "Model A prompt contrasts"
    a <- glmm_forest(primary, layout, columns, paste(primary_label, target, sep = " | "), x,
                      paste(context, subtitle, sep = " | "), a_limits, odds_ratio = odds)
    b <- glmm_forest(factorial, factorial_layout, columns, paste("Model B simple contrasts", target, sep = " | "), x,
                      paste(context, subtitle, sep = " | "), axis_limits(factorial), odds_ratio = odds)
    s <- glmm_forest(comparisons, layout, columns, paste("Model A random-effects sensitivity", target, sep = " | "), x,
                      paste(context, subtitle, sep = " | "), a_limits,
                      model_comparison = TRUE, odds_ratio = odds)
    a_file <- switch(scale, conditional = "glmm_model_a_contrasts.tiff",
                     marginal = "glmm_model_a_marginal.tiff", or = "glmm_model_a_or.tiff")
    b_file <- paste0("glmm_model_b_contrasts_", scale, ".tiff")
    s_file <- switch(scale, conditional = "glmm_model_a_sensitivity.tiff",
                     marginal = "glmm_model_a_sensitivity_marginal.tiff", or = "glmm_model_a_sensitivity_or.tiff")
    save_prompt_tiff(a, file.path(output_dir, a_file))
    save_prompt_tiff(b, file.path(output_dir, b_file), height = 8.5)
    save_prompt_tiff(s, file.path(output_dir, s_file))
  }
  save_prompt_tiff(glmm_factorial_profile(probabilities, FALSE, outcome, context),
                   file.path(output_dir, "glmm_model_b_interaction.tiff"))
  save_prompt_tiff(glmm_factorial_profile(probabilities, TRUE, outcome, context),
                   file.path(output_dir, "glmm_model_b_interaction_marginal.tiff"))
}

plot_paired_secondary <- function(paired, output_dir) {
  layout <- prompt_contrast_layout()
  gap <- paired$endpoint_gap
  gap$llm <- llm_display_factor(gap$llm)
  gap$y <- layout$row_y[match(gap$prompt_variant, layout$variants)]
  effect <- ggplot2::ggplot(gap, ggplot2::aes(x = endpoint_gap_pp, y = y)) +
    ggplot2::geom_hline(yintercept = layout$dividers, colour = "#E7E7E7", linewidth = 0.42) +
    ggplot2::geom_vline(xintercept = 0, colour = "#616161", linewidth = 0.48, linetype = "dashed") +
    ggplot2::geom_segment(ggplot2::aes(x = pointwise_lower_pp, xend = pointwise_upper_pp, yend = y),
                          linewidth = 0.62, colour = "#0077AC") +
    ggplot2::geom_point(size = 2.65, colour = "#0077AC") +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1) +
    ggplot2::scale_y_continuous(breaks = rev(layout$row_y), labels = rev(layout$labels),
                                limits = layout$ylim, expand = c(0, 0)) +
    ggplot2::labs(title = "Paired difference between the Exact match and Partial match gains",
                  x = "Exact match gain minus Partial match gain (percentage points)", y = NULL) +
    prompt_plot_theme() + forest_facet_border()
  save_prompt_tiff(effect, file.path(output_dir, "paired_endpoint_gap.tiff"))
  plot_match_transitions(paired$transitions, file.path(output_dir, "paired_match_transitions.tiff"))
}

draw_match_transitions <- function(plot) {
  heatmap <- ggplot2::ggplotGrob(plot)
  strips <- heatmap$layout[startsWith(heatmap$layout$name, "strip-t-"), ]
  strips <- strips[order(strips$l), ]
  if (nrow(strips) != length(PRESENTATIONS) * length(INSTRUCTIONS)) {
    stop("Expected a column for each prompt variant in the transition heatmap.")
  }
  groups <- matrix(seq_len(nrow(strips)), nrow = length(INSTRUCTIONS))
  heading_row <- min(strips$t)
  labels <- lapply(PRESENTATION_LABELS, function(label) {
    grid::textGrob(label, gp = grid::gpar(fontface = "bold", fontsize = 11, fontfamily = "sans"))
  })
  heatmap <- gtable::gtable_add_rows(heatmap, grid::unit(20, "pt"), pos = heading_row - 1L)
  heatmap <- gtable::gtable_add_grob(heatmap, labels, t = heading_row,
    l = strips$l[groups[1L, ]], r = strips$r[groups[nrow(groups), ]], name = "presentation-heading")
  grid::grid.draw(heatmap)
}

plot_match_transitions <- function(data, path) {
  data$llm <- llm_display_factor(data$llm)
  design <- subset(prompt_design(), prompt_id != ORIGINAL_ID)
  data$prompt <- factor(data$prompt_variant, levels = design$prompt_variant)
  instruction_labels <- setNames(INSTRUCTION_LABELS[design$instruction], design$prompt_variant)
  data$original <- factor(data$original, levels = rev(MATCH_STATUS_LABELS))
  data$variant <- factor(data$variant, levels = MATCH_STATUS_LABELS)
  max_cases <- max(data$cases)
  data$label_color <- ifelse(data$cases > max_cases * 0.85, "white", "#111111")
  heatmap <- ggplot2::ggplot(data, ggplot2::aes(x = variant, y = original, fill = cases)) +
    ggplot2::geom_tile(colour = "white", linewidth = 0.48) +
    ggplot2::geom_text(ggplot2::aes(label = cases, colour = label_color), size = 3.15, show.legend = FALSE) +
    ggplot2::scale_fill_gradient(low = "#F0F6FA", high = "#0077AC", limits = c(0, max_cases),
                                 name = "Cases", guide = ggplot2::guide_colourbar(display = "rectangles")) +
    ggplot2::scale_colour_identity() +
    ggplot2::facet_grid(rows = ggplot2::vars(llm), cols = ggplot2::vars(prompt),
                       labeller = ggplot2::labeller(prompt = instruction_labels)) +
    ggplot2::scale_x_discrete(labels = setNames(c("M", "P", "E"), MATCH_STATUS_LABELS)) +
    ggplot2::labs(title = paste("Case transitions from", ORIGINAL_LABEL),
                  x = "Prompt variant result (M = Miss, P = Partial match only, E = Exact match)",
                  y = paste(ORIGINAL_LABEL, "result")) +
    prompt_plot_theme() +
    ggplot2::theme(panel.grid = ggplot2::element_blank(), strip.text.x = ggplot2::element_text(size = 9.2),
                   strip.text.y = ggplot2::element_text(angle = 0, size = 10.5),
                   axis.line.x = ggplot2::element_blank(), axis.ticks.x = ggplot2::element_blank(),
                   legend.key.width = grid::unit(13, "mm"),
                   panel.spacing = grid::unit(0.65, "lines"))
  save_prompt_formats(heatmap, path, height = 5.8, draw = draw_match_transitions)
}

# GLMM contrasts use the same reference grid on both scales. Within each
# stratum, every grid row denotes one observed design cell with random effects
# set to zero. Regridding before the contrast gives a delta-method CI in pp.
contrast_table <- function(means, marginal_means, method, by_columns) {
  logit <- emmeans::contrast(means, method = method)
  response <- emmeans::contrast(emmeans::regrid(means, transform = "response"), method = method)
  link <- as.data.frame(summary(logit, type = "link", infer = c(TRUE, TRUE), adjust = "none"))
  pp <- as.data.frame(summary(response, infer = c(TRUE, FALSE), adjust = "none"))
  marginal_response <- emmeans::contrast(emmeans::regrid(marginal_means, transform = "response"), method = method)
  marginal <- as.data.frame(summary(marginal_response, infer = c(TRUE, FALSE), adjust = "none"))
  keys <- c(by_columns, "contrast")
  stopifnot(identical(lapply(link[keys], as.character), lapply(pp[keys], as.character)))
  stopifnot(identical(lapply(link[keys], as.character), lapply(marginal[keys], as.character)))
  cbind(link[keys], odds_ratio = exp(link$estimate),
        or_lower = exp(link$asymp.LCL), or_upper = exp(link$asymp.UCL),
        delta_model_pp = 100 * pp$estimate, pp_lower = 100 * pp$asymp.LCL,
        pp_upper = 100 * pp$asymp.UCL,
        delta_marginal_pp = 100 * marginal$estimate, marginal_pp_lower = 100 * marginal$asymp.LCL,
        marginal_pp_upper = 100 * marginal$asymp.UCL, p_wald = link$p.value)
}

marginal_probability_grid <- function(fit, grid, variables, sigma) {
  linear <- emmeans::emmeans(grid, reformulate(variables))
  link <- as.data.frame(summary(linear, type = "link", infer = c(FALSE, FALSE)))
  levels <- lapply(model.frame(fit)[variables], levels)
  cells <- expand.grid(levels, KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  key <- function(data) do.call(paste, data[variables])
  index <- match(key(cells), key(link))
  stopifnot(!anyNA(index), nrow(link) == nrow(cells))

  # Independent Gaussian intercepts enter through their summed variance.
  # The delta covariance propagates fixed-effect uncertainty at that fitted variance.
  averaged <- vapply(link$emmean[index], function(eta) {
    average <- function(fun) stats::integrate(function(z) fun(plogis(eta + sigma * z)) * dnorm(z),
                                              -Inf, Inf, rel.tol = 1e-9)$value
    c(probability = average(identity), slope = average(function(p) p * (1 - p)))
  }, numeric(2))
  p <- averaged[1L, ]
  jacobian <- averaged[2L, ] / (p * (1 - p))
  covariance <- stats::vcov(linear)[index, index] * outer(jacobian, jacobian)
  emmeans::emmobj(bhat = qlogis(p), V = covariance, levels = levels, df = Inf, tran = "logit")
}

fit_analysis <- function(data, outcome, model_name, nAGQ = 1L, start_fit = NULL) {
  factorial <- model_name == "B_factorial"
  nested <- model_name == "A_nested_sensitivity"
  rhs <- if (factorial) "instruction * presentation * llm" else "prompt_variant * llm"
  if (factorial) data <- droplevels(data[data$prompt_variant != "original", ])
  formula <- as.formula(paste(outcome, "~", rhs, "+ (1 | case_id)",
                             if (nested) "+ (1 | case_llm)" else ""), env = globalenv())
  start <- if (!is.null(start_fit)) list(theta = lme4::getME(start_fit, "theta"), fixef = lme4::fixef(start_fit))
  message("Fitting ", model_name, " for ", outcome, " nAGQ=", nAGQ, " n=", nrow(data))
  fit_warnings <- character()
  fit <- withCallingHandlers(lme4::glmer(
    formula, data = data, family = binomial(), nAGQ = nAGQ, start = start, na.action = na.fail,
    control = lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000),
                                  nAGQ0initStep = is.null(start_fit))
  ), warning = function(w) {
    fit_warnings <<- c(fit_warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  summarize_analysis(fit, outcome, model_name, fit_warnings)
}

summarize_analysis <- function(fit, outcome, model_name, fit_warnings = character()) {
  fit_warnings <- fit_warnings[!is.na(fit_warnings) & nzchar(fit_warnings)]
  factorial <- model_name == "B_factorial"
  frame <- model.frame(fit)
  opt <- fit@optinfo
  singular <- lme4::isSingular(fit)
  diagnostics <- data.frame(
    n_rows = nobs(fit), n_cases = nlevels(frame$case_id), singular = singular,
    optimizer = opt$optimizer, optimizer_code = opt$conv$opt,
    derivative_checks_available = !is.null(opt$derivs),
    convergence_messages = paste(opt$conv$lme4$messages, collapse = " | "),
    fit_warnings = paste(unique(fit_warnings), collapse = " | ")
  )
  random <- as.data.frame(lme4::VarCorr(fit))
  for (i in seq_len(nrow(random))) diagnostics[[paste0("sd_", random$grp[i])]] <- random$sdcor[i]
  if (!"sd_case_llm" %in% names(diagnostics)) diagnostics$sd_case_llm <- NA_real_
  if (singular || length(opt$conv$lme4$messages) || length(fit_warnings) || opt$conv$opt != 0) {
    message("Review this fit in glmm_diagnostics.csv.")
  }

  grid <- emmeans::ref_grid(fit, data = frame)
  variables <- if (factorial) c("instruction", "presentation", "llm") else c("prompt_variant", "llm")
  marginal <- marginal_probability_grid(fit, grid, variables, sqrt(sum(random$vcov)))
  cell_specs <- if (factorial) ~ instruction * presentation | llm else ~ prompt_variant | llm
  cell_means <- emmeans::emmeans(grid, cell_specs)
  marginal_means <- emmeans::emmeans(marginal, cell_specs)
  cells <- as.data.frame(summary(cell_means, type = "response", infer = c(TRUE, FALSE)))
  marginal_cells <- as.data.frame(summary(marginal_means, type = "response", infer = c(TRUE, FALSE)))
  stopifnot(identical(lapply(cells[variables], as.character), lapply(marginal_cells[variables], as.character)))
  cells <- data.frame(
    llm = cells$llm,
    prompt_variant = if (factorial) with(cells, paste(presentation, instruction, sep = "_")) else
      as.character(cells$prompt_variant),
    predicted_pct_re_zero = 100 * cells$prob,
    lower_pct = 100 * cells$asymp.LCL, upper_pct = 100 * cells$asymp.UCL,
    predicted_pct_marginal = 100 * marginal_cells$response,
    marginal_lower_pct = 100 * marginal_cells$asymp.LCL,
    marginal_upper_pct = 100 * marginal_cells$asymp.UCL
  )

  coefficients <- coef(summary(fit))
  beta <- coefficients[, "Estimate"]
  width <- qnorm(0.975) * coefficients[, "Std. Error"]
  effects <- data.frame(term = rownames(coefficients), beta = beta,
                        beta_lower = beta - width, beta_upper = beta + width,
                        exp_beta = exp(beta), exp_beta_lower = exp(beta - width),
                        exp_beta_upper = exp(beta + width),
                        row.names = NULL)
  tests <- as.data.frame(emmeans::joint_tests(grid))
  tests$llm <- NA_character_
  if (factorial) {
    by_llm <- as.data.frame(emmeans::joint_tests(grid, by = "llm"))
    by_llm <- by_llm[by_llm[["model term"]] == "instruction:presentation", ]
    tests <- rbind(tests, by_llm)
    tests <- tests[grepl(":", tests[["model term"]], fixed = TRUE), ]
    by_presentation <- emmeans::emmeans(grid, ~ instruction | presentation + llm)
    by_instruction <- emmeans::emmeans(grid, ~ presentation | instruction + llm)
    instruction <- contrast_table(by_presentation, emmeans::emmeans(marginal, ~ instruction | presentation + llm),
                                  "trt.vs.ctrl", c("presentation", "llm"))
    presentation <- contrast_table(by_instruction, emmeans::emmeans(marginal, ~ presentation | instruction + llm),
                                   "revpairwise", c("instruction", "llm"))
    comparisons <- rbind(
      data.frame(factor = "instruction", stratum = instruction$presentation,
                 instruction[setdiff(names(instruction), "presentation")]),
      data.frame(factor = "presentation", stratum = presentation$instruction,
                 presentation[setdiff(names(presentation), "instruction")])
    )
  } else {
    tests <- tests[tests[["model term"]] == "prompt_variant:llm", ]
    comparisons <- contrast_table(cell_means, marginal_means, "trt.vs.ctrl", "llm")
  }
  tests <- data.frame(term = tests[["model term"]], llm = tests$llm,
                      df1 = tests$df1, df2 = tests$df2, f_ratio = tests$F.ratio,
                      p_wald = tests$p.value)
  comparisons$p_holm_within_model_outcome <- p.adjust(comparisons$p_wald, method = "holm")
  tag <- function(table) data.frame(model = model_name, outcome = outcome, table, check.names = FALSE)
  list(fit = fit, diagnostics = tag(diagnostics), probabilities = tag(cells),
       effects = tag(effects), joint_tests = tag(tests), comparisons = tag(comparisons))
}

standalone_figure_index <- function(index) {
  files <- c("invalid_response_rates.tiff", "paired_match_transitions.tiff", "paired_valid_only_differences.tiff")
  selected <- match(files, basename(index$Datei))
  if (anyNA(selected)) stop("Missing a standalone figure in the output index.")
  index$Figure_legend_English[selected[1L]] <- paste(
    "Invalid output rates by ICD-10 prompt and LLM.",
    "Bars show the percentage of responses flagged as invalid. Numbers show counts of invalid responses.",
    "Horizontal error bars show pointwise 95% Clopper-Pearson confidence intervals.",
    "Dark blue denotes Llama 3.1 8B and dark orange denotes Llama 3.3 70B.",
    "Invalid responses were counted as failures in the end-to-end analysis.")
  index$Figure_legend_English[selected[2L]] <- paste(
    "Diagnosis-level coding transitions from Basic few-shot RAG to each prompt variant.",
    "Within each matrix, rows show the Basic few-shot RAG result and columns show the variant result.",
    "Numbers and color intensity represent paired diagnosis counts on a common scale.",
    "Columns M, P and E denote Miss, Partial match only and Exact match, respectively.",
    "Partial match only denotes a Partial match without an Exact match.")
  svg <- index[selected, , drop = FALSE]
  svg$Datei <- sub("\\.tiff$", ".svg", svg$Datei)
  rbind(index[!index$Datei %in% svg$Datei, , drop = FALSE], svg)
}

analysis_output_index <- function(subdirs, conditions, paired, paired_scope, rates, cases, lrt,
                                  probabilities, contrasts, factorial, diagnostics, calibration,
                                  agq_a, agq_b, valid_a, valid_b) {
  row <- function(file, type, area, questions, summary, legend = "") {
    data.frame(Datei = file.path(subdirs[[area]], file), Typ = type, Bereich = unname(areas[[area]]),
               Fragestellungen = questions, Kurzbefund = summary, Figure_legend_English = legend)
  }
  areas <- c(observed = "Beobachtet", paired = "Gepaart | End-to-End", paired_valid = "Gepaart | Valide Paare",
             exact = "GLMM | Exact match", agq = "GLMM | Quadratur", exact_valid = "GLMM | Valide Antworten",
             partial = "GLMM | Partial match", glmm = "GLMM | Tabellen", reporting = "Dokumentation", manuscript = "Manuskript")
  pp <- function(x, digits = 2L) sub("\\.", ",", sprintf("%+.*f", digits, x))
  over <- function(d, column, digits = 2L) paste(pp(min(d[[column]]), digits), "bis", pp(max(d[[column]]), digits), "pp")
  lang <- function(x) formatC(x, digits = 2, format = "f", decimal.mark = ",")
  scope_70 <- subset(paired$comparisons, llm == LLMS[2L])
  exact_70 <- subset(scope_70, outcome == "correct")
  partial_70 <- subset(scope_70, outcome == "partial_correct")
  observed_summary <- sprintf("Llama 3.3 70B gegen Basic few-shot RAG, Exact match %s (%d/9 mit Holm-p < 0,05), Partial match %s (%d/9).",
                              over(exact_70, "delta_pp"), sum(exact_70$p_holm_within_outcome < 0.05),
                              over(partial_70, "delta_pp"), sum(partial_70$p_holm_within_outcome < 0.05))
  baseline <- subset(conditions, llm == LLMS[2L] & prompt_variant == "original")
  baseline_summary <- sprintf("Llama 3.3 70B mit Basic few-shot RAG: %s %% Exact match und %s %% Partial match bei %d F\u00e4llen.",
                              lang(baseline$accuracy_pct[baseline$outcome == "correct"]),
                              lang(baseline$accuracy_pct[baseline$outcome == "partial_correct"]),
                              baseline$n_cases[1L])
  gap <- subset(paired$endpoint_gap, llm == LLMS[2L] & prompt_variant == "candidate_constraint")
  gap_summary <- sprintf("Llama 3.3 70B, Zero-shot (candidate codes) / constrained. Gewinn bei Exact match minus Gewinn bei Partial match %s pp (95%%-KI %s bis %s).",
                         pp(gap$endpoint_gap_pp), pp(gap$pointwise_lower_pp), pp(gap$pointwise_upper_pp))
  transitions <- subset(paired$transitions, llm == LLMS[2L] & prompt_variant == "candidate_constraint")
  upgrades <- subset(transitions, original == "Partial match only" & variant == "Exact match")$cases
  gained <- sum(subset(transitions, original != "Exact match" & variant == "Exact match")$cases)
  transition_summary <- sprintf("Llama 3.3 70B, Zero-shot (candidate codes) / constrained. %d von %d neuen Exact match Treffern waren zuvor nur teilrichtig.",
                                upgrades, gained)
  rows <- rbind(
    row("condition_scores_ci.csv", "Tabelle", "observed",
        "Wie hoch sind Exact match und Partial match pro Prompt und LLM? Wie gro\u00df sind die Nenner und punktweisen 95%-KI?", baseline_summary),
    row("condition_scores_bars.png", "Abbildung", "observed",
        "Wie unterscheiden sich die beobachteten Trefferquoten zwischen Prompts, LLMs und Endpunkten?", baseline_summary),
    row("condition_scores_bars_ci.png", "Abbildung", "observed",
         "Welche Trefferquoten und 95%-KI beobachtet man pro Bedingung? Wo liegen sie relativ zu den Genauigkeitsgrenzen?", baseline_summary),
    row("paired_differences_vs_original.csv", "Tabelle", "paired",
        "Wie gro\u00df ist die \u00c4nderung gegen\u00fcber Basic few-shot RAG? Wie viele F\u00e4lle gewinnen oder verlieren einen Treffer? Welche Kontraste tragen nach Holm-Korrektur?", observed_summary),
    row("paired_exact_partial_differences_ggplot.tiff", "Abbildung", "paired",
        "Welche Prompts \u00e4ndern Exact match oder Partial match? Wie gro\u00df sind die gepaarten Unterschiede und ihre 95%-KI?", observed_summary),
    row("paired_endpoint_gap.csv", "Tabelle", "paired",
        "Wie stark unterscheiden sich Gewinne bei Exact match und Partial match auf denselben F\u00e4llen? Welche Unterschiede tragen nach Holm-Korrektur?", gap_summary),
    row("paired_endpoint_gap.tiff", "Abbildung", "paired",
        "Bei welchen Prompts ist der Gewinn bei Exact match gr\u00f6\u00dfer als bei Partial match und wie pr\u00e4zise?", gap_summary),
    row("paired_match_transitions.csv", "Tabelle", "paired",
        "Welche F\u00e4lle wechseln zwischen Fehlklassifikation, Partial match only und Exact match? Wie viele verbessern oder verschlechtern sich?", transition_summary),
    row("paired_match_transitions.tiff", "Abbildung", "paired",
        "Woher kommen neu exakte Treffer? Welche Treffer gehen zugleich verloren?", transition_summary),
    row("identical_outcomes.csv", "Tabelle", "paired",
        "Welche Promptpaare haben je LLM f\u00fcr jeden Fall identische Trefferindikatoren?", paste(nrow(paired$identical_outcomes), "identische Promptpaare je LLM."))
  )
  observed <- paste("Observed Exact match and Partial match accuracy by prompt and LLM for ICD-10 coding.",
                     "Dark blue denotes Llama 3.1 8B and dark orange denotes Llama 3.3 70B. Hatching denotes Partial match.",
                    "Bars show the percentage of diagnoses meeting each endpoint. Partial match includes Exact match. Invalid outputs count as failures.",
                    sprintf("Each prompt-LLM combination was evaluated on %d diagnoses.", baseline$n_cases[1L]))
  bars_ci_legend <- paste(observed, "Error bars show pointwise 95% Clopper-Pearson confidence intervals.",
                          ACCURACY_LIMIT_LEGEND)
  paired_legend <- paste(
    "Paired changes in observed Exact match and Partial match accuracy relative to Basic few-shot RAG.",
    "Points show prompt variant minus Basic few-shot RAG in percentage points.",
    "Filled circles denote Exact match and open diamonds denote Partial match. Dark blue denotes Llama 3.1 8B and dark orange denotes Llama 3.3 70B.",
    "Horizontal lines show pointwise 95% percentile intervals from resampling diagnoses jointly across conditions.",
    "Facets show Llama 3.1 8B and Llama 3.3 70B.")
  manuscript_legend <- paste("Top.", bars_ci_legend, "Bottom.", paired_legend)
  legends <- c(
    "condition_scores_bars.png" = observed,
    "condition_scores_bars_ci.png" = bars_ci_legend,
    "paired_exact_partial_differences_ggplot.tiff" = paired_legend,
    "paired_endpoint_gap.tiff" = paste(
      "Paired difference between the Exact match gain and the Partial match gain for each prompt and LLM.",
      "Each gain is measured relative to Basic few-shot RAG. Positive values indicate a greater Exact match gain.",
      "Horizontal lines show pointwise 95% percentile intervals from a joint diagnosis-level bootstrap.")
  )
  rows$Figure_legend_English <- unname(legends[basename(rows$Datei)])
  rows$Figure_legend_English[is.na(rows$Figure_legend_English)] <- ""
  f <- function(x, digits = 2L) formatC(x, digits = digits, format = "f", decimal.mark = ",")
  signed <- function(x) sub("\\.", ",", sprintf("%+.2f", x))
  bias <- function(id) {
    x <- calibration[calibration$fit_id == id, ]
    paste0("Bias ", signed(x$min_bias_pp), " bis ", signed(x$max_bias_pp),
           " pp; mittlere absolute Abweichung ", f(x$mean_absolute_error_pp), " pp.")
  }
  invalid_summary <- paste0(sum(rates$n_invalid), " von ", sum(rates$n_total), " Antworten ung\u00fcltig (",
                            f(100 * sum(rates$n_invalid) / sum(rates$n_total)), " %). Je Zelle ",
                            min(rates$n_invalid), " bis ", max(rates$n_invalid), " ung\u00fcltige Antworten.")
  primary_id <- if (lrt$primary_model == "A_nested_sensitivity") "A_exact_nested" else "A_exact"
  selection <- paste0("LR = ", f(lrt$lr_chisq, 1L), "; log10(p) = ", f(lrt$log10_p_boundary, 1L),
                      ". Prim\u00e4r: ", if (primary_id == "A_exact_nested") "A mit Diagnose\u00d7LLM-Interzept." else "A mit Diagnoseinterzept.")
  exact_base <- contrasts[contrasts$fit_id == primary_id, ]
  partial_base <- subset(contrasts, fit_id == "A_partial")
  partial_warning <- paste0(cases$always_partial_match, " von ", cases$n_cases,
                            " Diagnosen immer mindestens teilrichtig. ", bias("A_partial"))
  ci_cond <- "Horizontal lines show pointwise 95% delta-method confidence intervals."
  ci_marg <- paste(ci_cond, "The fitted random-intercept variances were held fixed for interval calculation.")
  ci_or <- "Horizontal lines show pointwise 95% Wald confidence intervals. The logarithmic axis has a reference line at 1."
  cal_legend <- paste("Observed accuracy and fitted population-averaged probabilities by prompt and LLM.",
                      "Each point is one condition within a model and analysis population.",
                      "The identity line marks agreement. Predictions were integrated over the fitted Gaussian random-intercept distribution.",
                      "Observed denominators match the fit population.")
  sensitivity_legend <- paste("Population-averaged Exact match contrasts against Basic few-shot RAG, in percentage points, by LLM.",
                              ci_marg)
  observed_rows <- rbind(
    row("condition_scores_valid_only_ci.csv", "Tabelle", "observed",
        "Wie hoch sind Exact match und Partial match unter den validen Antworten pro Bedingung?",
        paste("Nenner pro Bedingung:", min(rates$n_valid), "bis", max(rates$n_valid), "valide Antworten.")),
    row("invalid_response_rates.csv", "Tabelle", "observed",
        "Wie h\u00e4ufig sind ung\u00fcltige Antworten je Prompt und LLM? Wie gro\u00df sind die Nenner und die punktweisen 95%-KI?", invalid_summary),
    row("invalid_response_rates.tiff", "Abbildung", "observed",
        "Bei welchen Prompts \u00e4ndert sich die H\u00e4ufigkeit ung\u00fcltiger Antworten?", invalid_summary),
    row("paired_validity_sensitivity.csv", "Tabelle", "paired_valid",
        "Wie \u00e4ndern sich die beobachteten Promptkontraste, wenn beide Antworten valide sein m\u00fcssen? Wie viele Diagnosen entfallen?",
        paste0("Maximal ", max(paired_scope$n_excluded_either_invalid), " ausgeschlossene Paare je Kontrast. Gr\u00f6\u00dfte Verschiebung ",
               f(max(abs(paired_scope$change_delta_pp))), " pp.")),
    row("paired_valid_only_differences.tiff", "Abbildung", "paired_valid",
        "Welche Kontraste f\u00fcr Exact match und Partial match bleiben unter validen Antwortpaaren sichtbar?",
        paste("Je Kontrast werden", min(paired_scope$n_cases_valid_pairs), "bis", max(paired_scope$n_cases_valid_pairs), "Diagnosen ausgewertet."),
        paste("Paired differences in Exact match and Partial match accuracy against Basic few-shot RAG, in percentage points.",
              "Each contrast includes only diagnoses for which both responses were valid for that LLM.",
               "Filled circles denote Exact match and open diamonds denote Partial match. Dark blue denotes Llama 3.1 8B and dark orange denotes Llama 3.3 70B.",
              "Horizontal lines indicate pointwise 95% percentile intervals from a diagnosis-level bootstrap of eligible pairs."))
  )

  glmm_rows <- rbind(
    row("glmm_vs_original.csv", "Tabelle", "glmm", "Wie unterscheiden sich die Prompts von Basic few-shot RAG nach LLM und Fit?",
        paste(selection, "Bedingte OR, bedingte und populationsgemittelte pp sowie Holm-p je Fit.")),
    row("glmm_probabilities.csv", "Tabelle", "glmm", "Welche bedingten und populationsgemittelten Trefferquoten sagt jeder Fit je Zelle voraus?",
        paste(nrow(probabilities), "Vorhersagen der", nrow(diagnostics), "Fits mit punktweisen Intervallen.")),
    row("glmm_factorial_contrasts.csv", "Tabelle", "glmm",
        "Wie unterscheiden sich Instruktionen bei gleicher Pr\u00e4sentation und Pr\u00e4sentationen bei gleicher Instruktion?",
        paste(nrow(factorial), "einfache Faktorkontraste mit pp, OR, KI und Holm-p.")),
    row("glmm_joint_tests.csv", "Tabelle", "glmm", "Variieren die Prompt- oder Faktoreffekte nach LLM?",
        "Globale Wald-Tests auf der Logit-Skala mit unadjustierten p-Werten."),
    row("glmm_fixed_effects.csv", "Tabelle", "glmm", "Welche festen Logit-Koeffizienten und Wald-Intervalle hat jeder Fit?",
        "Einfache OR-Kontraste stehen in den beiden Kontrasttabellen."),
    row("glmm_diagnostics.csv", "Tabelle", "glmm", "Welche Fits sind singul\u00e4r oder melden Konvergenzprobleme? Wie gro\u00df sind die Zufallseffekt-SDs?",
        paste0(nrow(diagnostics), " Fits, ", sum(diagnostics$singular), " singul\u00e4r. Partial-SD Diagnose: ",
               paste(f(diagnostics$sd_case_id[diagnostics$outcome == "partial_correct"]), collapse = " / "), " Logits f\u00fcr A / B / A erweitert.")),
    row("glmm_random_effects_lrt.csv", "Tabelle", "glmm", "Verbessert der Diagnose\u00d7LLM-Interzept Exact match? Welche Struktur wird prim\u00e4r verwendet?",
        selection),
    row("glmm_calibration_cells.csv", "Tabelle", "glmm", "Wie weit liegen die populationsgemittelten Vorhersagen von der beobachteten Quote je Bedingung entfernt?",
        paste("Prim\u00e4res Modell f\u00fcr Exact match.", bias(primary_id), "Modell A f\u00fcr Partial match.", bias("A_partial"))),
    row("glmm_calibration_summary.csv", "Tabelle", "glmm", "Wie unterscheiden sich die mittleren und maximalen Kalibrierungsfehler zwischen Fits?",
        paste("Exact match, Modell A mit Laplace.", bias("A_exact"), "Exact match, Modell A mit AGQ 20.", bias("A_exact_AGQ20"))),
    row("partial_case_consistency.csv", "Tabelle", "partial", "Wie viele Diagnosen sind in allen oder keiner der 20 Bedingungen mindestens teilrichtig?",
        partial_warning),
    row("glmm_calibration.tiff", "Abbildung", "partial", "Welche systematischen Abweichungen zeigt die Kalibrierung f\u00fcr Partial match?",
        paste(partial_warning, "Modellsch\u00e4tzungen nur explorativ."), paste("Partial match model calibration.", cal_legend)),
    row("glmm_calibration.tiff", "Abbildung", "exact", "Wie beeinflussen Zufallseffekte, Quadratur und Analysepopulation die Kalibrierung f\u00fcr Exact match?",
        paste("Prim\u00e4res Modell f\u00fcr Exact match.", bias(primary_id)),
        paste("Exact match model calibration.", cal_legend,
              "The sensitivity fits used 20 adaptive Gauss-Hermite points for scalar-intercept models or restricted the analysis to valid outputs.")),
    row("glmm_quadrature_a.csv", "Tabelle", "agq", "Wie stark \u00e4ndern sich die Promptkontraste f\u00fcr Exact match von A mit 20 Quadraturpunkten?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(agq_a$change_marginal_pp))), "pp.")),
    row("glmm_quadrature_b.csv", "Tabelle", "agq", "Wie stark \u00e4ndern sich die einfachen Faktorkontraste f\u00fcr Exact match von B mit 20 Quadraturpunkten?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(agq_b$change_marginal_pp))), "pp.")),
    row("glmm_quadrature_a.tiff", "Abbildung", "agq", "Wie stabil sind die marginalen Promptkontraste f\u00fcr Exact match von A gegen\u00fcber der Likelihood-N\u00e4herung?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(agq_a$change_marginal_pp))), "pp."),
        paste(sensitivity_legend, "Model A was fitted with a diagnosis-level random intercept and compared under Laplace and 20-point adaptive Gauss-Hermite quadrature.")),
    row("glmm_validity_a.csv", "Tabelle", "exact_valid", "Wie \u00e4ndern sich die Promptkontraste f\u00fcr Exact match nach Ausschluss invalider Antworten?",
        paste("Beide A-Strukturen. Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(valid_a$change_marginal_pp))), "pp.")),
    row("glmm_validity_b.csv", "Tabelle", "exact_valid", "Wie \u00e4ndern sich die einfachen Faktorkontraste f\u00fcr Exact match von B unter validen Antworten?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(valid_b$change_marginal_pp))), "pp.")),
    row("glmm_validity_a.tiff", "Abbildung", "exact_valid", "Wie robust sind die marginalen Kontraste des prim\u00e4ren Exact-Modells bei validen Antworten?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung im prim\u00e4ren Modell:",
              f(max(abs(valid_a$change_marginal_pp[valid_a$model == lrt$primary_model]))), "pp."),
        paste(sensitivity_legend, "Both fits use the selected random-effects structure.",
              "The end-to-end analysis counts invalid responses as failures. The valid-only fit excludes invalid outputs from each condition.")),
    row("glmm_quadrature_b.tiff", "Abbildung", "agq", "Wie stabil sind die marginalen Faktorkontraste f\u00fcr Exact match von B gegen\u00fcber der Likelihood-N\u00e4herung?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(agq_b$change_marginal_pp))), "pp."),
        paste("Population-averaged simple Exact match contrasts between instruction or presentation levels, by LLM.",
              "The first listed condition is compared with the second in percentage points. Same-data Model B fits used Laplace or 20-point adaptive Gauss-Hermite quadrature.", ci_marg)),
    row("glmm_validity_b.tiff", "Abbildung", "exact_valid", "Welche marginalen Faktorkontraste f\u00fcr Exact match bleiben unter validen Antworten sichtbar?",
        paste("Gr\u00f6\u00dfte marginale Verschiebung:", f(max(abs(valid_b$change_marginal_pp))), "pp."),
        paste("Population-averaged simple Exact match contrasts between instruction or presentation levels, by LLM.",
              "The first listed condition is compared with the second in percentage points.",
              "The end-to-end Model B fit counts invalid responses as failures. The valid-only fit excludes invalid outputs.", ci_marg)),
    row("glmm_models.rds", "Modelldatei", "reporting", "Welche Fit-Objekte lassen sich reproduzierbar weiterverwenden?",
        paste(nrow(diagnostics), "benannte Fit-Objekte.")),
    row("session_info.txt", "Protokoll", "reporting", "Wie wurde die Abweichung vom Analyseplan dokumentiert? Welche Population, Sch\u00e4tzverfahren und Versionen wurden verwendet?",
        "End-to-End Exact match prim\u00e4r; Valid-only und Quadratur als Sensitivit\u00e4tsanalysen; Partial-GLMMs als Diagnostik.")
  )

  figures <- lapply(c("exact", "partial"), function(folder) {
    exact <- folder == "exact"
    endpoint <- if (exact) "Exact match" else "Partial match"
    scope <- if (exact) "Invalid responses counted as failures in the end-to-end analysis." else
      "These exploratory fits show in-sample miscalibration and are presented for diagnostic inspection."
    struct <- if (exact && primary_id == "A_exact_nested") "random intercepts for diagnosis and diagnosis by LLM." else "a diagnosis-level random intercept."
    model_a <- paste(endpoint, "Model A includes a prompt-by-LLM interaction and", struct, scope)
    model_b <- paste(endpoint, "Model B includes instruction, presentation, LLM and their interactions across the nine non-original prompts.", scope)
    compare <- paste(endpoint, "sensitivity to the random-effects specification.",
                     "Circles show the model with a diagnosis intercept. Diamonds show the model adding a diagnosis-by-LLM intercept.", scope)
    desc <- function(file, question, legend, summary) row(file, "Abbildung", folder, question, summary, legend)
    base <- if (exact) exact_base else partial_base
    id <- if (exact) primary_id else "A_partial"
    comparison <- contrasts[contrasts$fit_id == if (exact) "A_exact_nested" else "A_partial_nested", ]
    simple <- contrasts[contrasts$fit_id == if (exact) "A_exact" else "A_partial", ]
    comparison <- comparison[match(paste(simple$llm, simple$contrast), paste(comparison$llm, comparison$contrast)), ]
    range_summary <- function(x) paste0("Sch\u00e4tzwerte von ", f(min(x)), " bis ", f(max(x)), if (exact) "." else ". Nur explorativ.")
    structure_shift <- function(x) paste0("Gr\u00f6\u00dfte absolute Verschiebung: ", f(max(abs(x))), " pp.", if (exact) "" else " Nur explorativ.")
    simple_b <- factorial[factorial$fit_id == if (exact) "B_exact" else "B_partial", ]
    profile <- probabilities[probabilities$fit_id == if (exact) "B_exact" else "B_partial", ]
    rbind(
      desc("glmm_model_a_contrasts.tiff", "Wie gro\u00df sind bedingte Unterschiede gegen Basic few-shot RAG je Prompt und LLM?",
           paste(model_a, "Points show variant minus Basic few-shot RAG in percentage points with all random intercepts set to zero.", ci_cond),
           range_summary(base$delta_model_pp)),
      desc("glmm_model_a_marginal.tiff", "Wie gro\u00df sind populationsgemittelte Unterschiede gegen Basic few-shot RAG je Prompt und LLM?",
           paste(model_a, "Probabilities were averaged over the fitted random-intercept distribution before calculating differences against Basic few-shot RAG in percentage points.", ci_marg),
           paste(range_summary(base$delta_marginal_pp), bias(id))),
      desc("glmm_model_a_or.tiff", "Um welchen Faktor \u00e4ndern sich die bedingten Trefferchancen gegen Basic few-shot RAG je Prompt und LLM?",
           paste(model_a, "Odds ratios compare the variant with Basic few-shot RAG at common random-intercept values.", ci_or),
           range_summary(base$odds_ratio)),
      desc("glmm_model_b_interaction.tiff", "Wie variiert die bedingte Trefferquote nach Instruktion, Pr\u00e4sentation und LLM?",
           paste(model_b, "Points show predicted accuracy at a zero diagnosis intercept. Lines connect instruction levels within each presentation.",
                 "Error bars show pointwise 95% intervals back-transformed from the logit scale."), range_summary(profile$predicted_pct_re_zero)),
      desc("glmm_model_b_interaction_marginal.tiff", "Wie sehen die Interaktionsprofile auf der populationsgemittelten Skala aus?",
           paste(model_b, "Predictions were integrated over the fitted diagnosis-intercept distribution. Lines connect instruction levels within each presentation.",
                 "Error bars show pointwise 95% delta-method intervals with the fitted intercept variance held fixed."), range_summary(profile$predicted_pct_marginal)),
      desc("glmm_model_b_contrasts_conditional.tiff", "Welche einfachen Faktorkontraste zeigen bedingte Unterschiede in pp?",
           paste(model_b, "Differences subtract the second listed condition from the first at a zero diagnosis intercept.", ci_cond),
           range_summary(simple_b$delta_model_pp)),
      desc("glmm_model_b_contrasts_marginal.tiff", "Welche einfachen Faktorkontraste zeigen populationsgemittelte Unterschiede in pp?",
           paste(model_b, "Differences subtract the second listed condition from the first after averaging over the fitted intercept distribution.", ci_marg),
           range_summary(simple_b$delta_marginal_pp)),
      desc("glmm_model_b_contrasts_or.tiff", "Wie stark unterscheiden sich die bedingten Chancen in den einfachen Faktorkontrasten?",
           paste(model_b, "Odds ratios compare the first listed condition with the second at a common diagnosis intercept.", ci_or),
           range_summary(simple_b$odds_ratio)),
      desc("glmm_model_a_sensitivity.tiff", "Wie empfindlich sind die bedingten Unterschiede gegen\u00fcber der Zufallseffektstruktur?",
           paste(compare, "Contrasts against Basic few-shot RAG set all random intercepts to zero and use percentage points.", ci_cond),
           structure_shift(comparison$delta_model_pp - simple$delta_model_pp)),
      desc("glmm_model_a_sensitivity_marginal.tiff", "Wie empfindlich sind die populationsgemittelten Unterschiede gegen\u00fcber der Zufallseffektstruktur?",
           paste(compare, "Each model's predictions were averaged over its fitted intercept distribution before forming contrasts against Basic few-shot RAG.", ci_marg),
           structure_shift(comparison$delta_marginal_pp - simple$delta_marginal_pp)),
      desc("glmm_model_a_sensitivity_or.tiff", "Wie empfindlich sind die bedingten OR gegen\u00fcber der Zufallseffektstruktur?",
           paste(compare, "Conditional odds ratios compare the same prompt contrasts against Basic few-shot RAG.", ci_or),
           paste0("Gr\u00f6\u00dfte relative Verschiebung: Faktor ",
                  f(max(comparison$odds_ratio / simple$odds_ratio, simple$odds_ratio / comparison$odds_ratio)), "."))
    )
  })
  manuscript_rows <- do.call(rbind, lapply(c("tiff", "svg"), function(ext) {
    row(paste0("icd10_prompt_ablation.", ext), "Abbildung", "manuscript",
        "Wie hoch sind die Trefferquoten relativ zu den Genauigkeitsgrenzen, und wie unterscheiden sich die Varianten von Basic few-shot RAG?",
        observed_summary, manuscript_legend)
  }))
  standalone_figure_index(rbind(rows, observed_rows, do.call(rbind, figures), glmm_rows, manuscript_rows))
}

fit_plan <- function() {
  a <- "A_prompt_by_llm"
  b <- "B_factorial"
  nested <- "A_nested_sensitivity"
  data.frame(
    fit_id = c("A_exact", "B_exact", "A_exact_nested", "A_partial", "B_partial",
               "A_partial_nested", "A_exact_AGQ20", "B_exact_AGQ20",
               "A_exact_valid", "B_exact_valid", "A_exact_nested_valid"),
    model = c(a, b, nested, a, b, nested, a, b, a, b, nested),
    outcome = c(rep("correct", 3L), rep("partial_correct", 3L), rep("correct", 5L)),
    population = c(rep("end_to_end", 8L), rep("valid_only", 3L)),
    n_agq = c(rep(1L, 6L), 20L, 20L, rep(1L, 3L))
  )
}

compare_random_effects <- function(simple, nested) {
  fits <- list(simple, nested)
  frames <- lapply(fits, model.frame)
  n_agq <- vapply(fits, function(fit) lme4::getME(fit, "devcomp")$dims[["nAGQ"]], numeric(1L))
  if (any(n_agq != 1L) || !identical(rownames(frames[[1L]]), rownames(frames[[2L]])) ||
      !all(vapply(names(frames[[1L]]), function(column) {
        identical(frames[[1L]][[column]], frames[[2L]][[column]])
      }, logical(1L)))) {
    stop("The random-effects comparison requires the same rows, response and likelihood approximation.")
  }
  comparison <- anova(simple, nested, refit = FALSE)
  lr <- comparison$Chisq[2L]
  df <- comparison[["Df"]][2L]
  if (df != 1L || !is.finite(lr)) stop("Expected a finite LRT for one added variance component.")
  log_p <- if (lr > 0) pchisq(lr, df, lower.tail = FALSE, log.p = TRUE) - log(2) else 0
  p_value <- exp(log_p)
  if (p_value == 0) p_value <- NA_real_
  acceptable <- !lme4::isSingular(nested) && nested@optinfo$conv$opt == 0 &&
    length(nested@optinfo$conv$lme4$messages) == 0L
  primary <- if (acceptable && log_p < log(0.05)) "A_nested_sensitivity" else "A_prompt_by_llm"
  data.frame(
    population = "end_to_end", outcome = "correct", n_agq = 1L, n_rows = nobs(simple),
    simple_aic = AIC(simple), nested_aic = AIC(nested),
    simple_log_likelihood = as.numeric(logLik(simple)), nested_log_likelihood = as.numeric(logLik(nested)),
    lr_chisq = lr, df = df, log10_p_chisq = pchisq(lr, df, lower.tail = FALSE, log.p = TRUE) / log(10),
    p_boundary = p_value, log10_p_boundary = log_p / log(10),
    added_intercept_sd = attr(lme4::VarCorr(nested)$case_llm, "stddev")[[1L]],
    nested_fit_acceptable = acceptable, primary_model = primary
  )
}

calibration_results <- function(probabilities, conditions) {
  keys <- c("population", "outcome", "prompt_variant", "llm")
  observed <- conditions[c(keys, "n_cases", "n_correct", "accuracy_pct")]
  names(observed)[names(observed) == "accuracy_pct"] <- "observed_pct"
  cells <- merge(probabilities, observed, by = keys, all.x = TRUE, sort = FALSE)
  if (nrow(cells) != nrow(probabilities) || anyNA(cells$observed_pct)) {
    stop("Missing or duplicate observed condition for GLMM calibration.")
  }
  cells$bias_pp <- cells$predicted_pct_marginal - cells$observed_pct
  summary <- do.call(rbind, lapply(split(cells, cells$fit_id), function(d) {
    d[1L, c("fit_id", "model", "outcome", "population", "n_agq", "is_primary")] |>
      cbind(n_cells = nrow(d), mean_bias_pp = mean(d$bias_pp),
            mean_absolute_error_pp = mean(abs(d$bias_pp)),
            min_bias_pp = min(d$bias_pp), max_bias_pp = max(d$bias_pp),
            max_absolute_error_pp = max(abs(d$bias_pp)))
  }))
  list(cells = cells, summary = summary)
}

sensitivity_contrasts <- function(reference, alternate, keys) {
  estimates <- c("delta_model_pp", "pp_lower", "pp_upper", "delta_marginal_pp",
                 "marginal_pp_lower", "marginal_pp_upper", "odds_ratio", "or_lower",
                 "or_upper", "p_holm_within_model_outcome")
  reference <- reference[c(keys, "fit_id", estimates)]
  alternate <- alternate[c(keys, "fit_id", estimates)]
  results <- merge(reference, alternate, by = keys, suffixes = c("_reference", "_sensitivity"))
  if (nrow(results) != nrow(reference) || nrow(results) != nrow(alternate)) {
    stop("Each sensitivity contrast must have one matching reference estimate.")
  }
  results$change_conditional_pp <- results$delta_model_pp_sensitivity - results$delta_model_pp_reference
  results$change_marginal_pp <- results$delta_marginal_pp_sensitivity - results$delta_marginal_pp_reference
  results$or_ratio <- results$odds_ratio_sensitivity / results$odds_ratio_reference
  results
}

plot_invalidity <- function(rates, path) {
  layout <- prompt_contrast_layout()
  variants <- c("original", layout$variants)
  rates$prompt <- factor(rates$prompt_variant, levels = rev(variants),
                         labels = rev(c(ORIGINAL_LABEL, layout$labels)))
  rates$llm <- llm_display_factor(rates$llm)
  colors <- setNames(unname(LLM_COLORS), unname(LLM_LABELS))
  interval <- ggplot2::aes(xmin = lower_pct, xmax = upper_pct)
  plot <- ggplot2::ggplot(rates, ggplot2::aes(x = invalid_pct, y = prompt)) +
    ggplot2::geom_col(ggplot2::aes(fill = llm), width = 0.62) +
    ggplot2::geom_errorbar(interval, orientation = "y", width = 0.26, colour = "white", linewidth = 0.92) +
    ggplot2::geom_errorbar(interval, orientation = "y", width = 0.26, colour = "#252525", linewidth = 0.49) +
    ggplot2::geom_text(ggplot2::aes(x = upper_pct, label = n_invalid),
                       hjust = 0, nudge_x = 0.13, size = 3.5) +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1L, scales = "fixed") +
    ggplot2::scale_fill_manual(values = colors, guide = "none") +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(0.025, 0.095))) +
    ggplot2::labs(title = "Invalid responses by prompt and LLM", x = "Invalid responses (%)", y = NULL) +
    prompt_plot_theme() + forest_facet_border()
  save_prompt_formats(plot, path)
}

plot_glmm_calibration <- function(cells, path, outcome) {
  model_labels <- c(A_prompt_by_llm = "Model A", B_factorial = "Model B",
                    A_nested_sensitivity = "Model A + case-by-LLM")
  cells$structure <- factor(model_labels[cells$model], levels = unname(model_labels))
  cells$llm <- llm_display_factor(cells$llm)
  cells$fit_setting <- ifelse(cells$population == "valid_only", "Valid responses",
                              ifelse(cells$n_agq == 20L, "End-to-end, AGQ 20", "End-to-end, Laplace"))
  limits <- range(c(cells$observed_pct, cells$predicted_pct_marginal)) + c(-1, 1)
  plot <- ggplot2::ggplot(cells, ggplot2::aes(x = observed_pct, y = predicted_pct_marginal,
                                               colour = fit_setting, shape = llm)) +
    ggplot2::geom_abline(colour = "#616161", linetype = "dashed") +
    ggplot2::geom_point(size = 2.4, alpha = 0.76) +
    ggplot2::facet_wrap(ggplot2::vars(structure), nrow = 1L) +
    ggplot2::coord_equal(xlim = limits, ylim = limits) +
    ggplot2::scale_colour_manual(name = NULL, values = c("End-to-end, AGQ 20" = "#D85D08",
      "End-to-end, Laplace" = "#0077AC", "Valid responses" = "#575A73")) +
    ggplot2::scale_shape_manual(name = NULL, values = c(19, 17)) +
    ggplot2::labs(title = paste(OUTCOME_LABELS[[outcome]], "model calibration"),
                  x = "Observed accuracy (%)", y = "Population-averaged accuracy (%)") +
    prompt_plot_theme()
  save_prompt_tiff(plot, path, height = 4.8)
}

plot_sensitivity_contrasts <- function(contrasts, path, reference_label, sensitivity_label, title,
                                       factorial = FALSE) {
  layout <- if (factorial) factorial_contrast_layout() else prompt_contrast_layout()
  indices <- if (factorial) {
    match(factorial_contrast_key(contrasts), factorial_contrast_key(layout$rows))
  } else {
    match(contrasts$contrast, paste(layout$variants, "- original"))
  }
  rows <- layout$row_y[indices]
  if (anyNA(rows)) stop("Missing contrast in forest plot layout.")
  series <- function(suffix, label, offset) {
    data.frame(llm = llm_display_factor(contrasts$llm), setting = label, y = rows + offset,
               delta = contrasts[[paste0("delta_marginal_pp_", suffix)]],
               lower = contrasts[[paste0("marginal_pp_lower_", suffix)]],
               upper = contrasts[[paste0("marginal_pp_upper_", suffix)]])
  }
  points <- rbind(series("reference", reference_label, 0.17),
                  series("sensitivity", sensitivity_label, -0.17))
  points$setting <- factor(points$setting, levels = c(reference_label, sensitivity_label))
  plot <- ggplot2::ggplot(points, ggplot2::aes(x = delta, y = y, colour = setting)) +
    ggplot2::geom_hline(yintercept = layout$dividers, colour = "#E7E7E7", linewidth = 0.42) +
    ggplot2::geom_vline(xintercept = 0, colour = "#616161", linewidth = 0.48, linetype = "dashed") +
    ggplot2::geom_segment(ggplot2::aes(x = lower, xend = upper, yend = y), linewidth = 0.6, alpha = 0.76) +
    ggplot2::geom_point(ggplot2::aes(shape = setting), size = 2.35) +
    ggplot2::facet_wrap(ggplot2::vars(llm), nrow = 1L) +
    ggplot2::scale_y_continuous(breaks = rev(layout$row_y), labels = rev(layout$labels),
                                limits = layout$ylim) +
    ggplot2::scale_colour_manual(name = NULL, values = c("#0077AC", "#D85D08")) +
    ggplot2::scale_shape_manual(name = NULL, values = c(19, 18)) +
    ggplot2::labs(title = title, y = NULL,
                  x = if (factorial) "Accuracy difference (percentage points)" else
                    paste0("Accuracy difference vs ", ORIGINAL_LABEL, " (percentage points)")) +
    prompt_plot_theme() + forest_facet_border()
  save_prompt_tiff(plot, path, height = if (factorial) 8.5 else 6.5)
}

write_output_index <- function(index, path) {
  # Write the text cells in UTF-8 even when R starts in the Windows C locale.
  quote_cell <- function(x) paste0('"', gsub('"', '""', enc2utf8(x), fixed = TRUE), '"')
  header <- paste(quote_cell(names(index)), collapse = ",")
  content <- do.call(paste, c(lapply(index, quote_cell), sep = ","))
  writeLines(enc2utf8(c(header, content)), path, useBytes = TRUE)
}

write_result_table <- function(table, path, design) {
  prompt_labels <- c(original = ORIGINAL_LABEL,
                     setNames(prompt_contrast_layout()$labels, design$prompt_variant[-1L]))
  factor_labels <- c(PRESENTATION_LABELS, INSTRUCTION_LABELS)
  label_fields <- list(llm = LLM_LABELS, outcome = OUTCOME_LABELS, instruction = INSTRUCTION_LABELS,
                       presentation = PRESENTATION_LABELS, stratum = factor_labels,
                       prompt_variant = prompt_labels, prompt_a = prompt_labels, prompt_b = prompt_labels)
  for (column in intersect(names(label_fields), names(table))) {
    table[[column]] <- unname(label_fields[[column]][as.character(table[[column]])])
  }
  if ("contrast" %in% names(table)) {
    table$contrast <- label_contrasts(table$contrast, c(prompt_labels, factor_labels), separator = " - ")
  }
  if ("term" %in% names(table)) {
    term_labels <- c(setNames(prompt_labels, paste0("prompt_variant", names(prompt_labels))),
                     setNames(LLM_LABELS, paste0("llm", LLMS)),
                     setNames(PRESENTATION_LABELS, paste0("presentation", PRESENTATIONS)),
                     setNames(INSTRUCTION_LABELS, paste0("instruction", INSTRUCTIONS)))
    table$term <- vapply(strsplit(as.character(table$term), ":", fixed = TRUE), function(parts) {
      matched <- parts %in% names(term_labels)
      parts[matched] <- term_labels[parts[matched]]
      paste(parts, collapse = ":")
    }, character(1L))
  }
  names(table)[names(table) == "original"] <- "basic_few_shot_rag"

  numeric <- vapply(table, is.numeric, logical(1L))
  counts <- "^(n_|gained|lost|left_|entered_|always_|never_|sometimes_|cases$|conditions_per_case$|optimizer_code$|df[12]?$)"
  for (column in names(table)[numeric]) {
    values <- table[[column]]
    present <- !is.na(values)
    if (grepl(counts, column) && all(values[present] == trunc(values[present]))) next
    values[!is.na(values) & abs(values) < 0.005 & !grepl("^p_", column)] <- 0
    formatted <- sprintf("%.2f", values)
    if (startsWith(column, "p_")) {
      tiny <- which(values > 0 & values < 0.01)
      formatted[tiny] <- sprintf("%.2e", values[tiny])
    }
    formatted[!present] <- NA_character_
    table[[column]] <- formatted
  }
  write.table(table, path, sep = ",", quote = which(!numeric), row.names = FALSE, fileEncoding = "UTF-8")
}

main <- function(args) {
  if (length(args) > 3L) {
    stop("Usage: Rscript prompt_ablation_icd10.R [input_dir] [output_dir] [bootstrap_replicates]")
  }
  input_dir <- if (length(args) >= 1L) args[1] else "glmm_prompt"
  output_dir <- if (length(args) >= 2L) args[2] else "glmm_prompt_results"
  iteration_arg <- if (length(args) >= 3L) args[3] else "5000"
  iterations <- suppressWarnings(as.integer(iteration_arg))
  if (!grepl("^[0-9]+$", iteration_arg) || is.na(iterations) || iterations < 100L) {
    stop("bootstrap_replicates must be an integer of at least 100.")
  }
  packages <- c("lme4", "emmeans", "ggplot2")
  missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing)) stop("Install the required R package(s): ", paste(missing, collapse = ", "))

  design <- prompt_design()
  input <- read_inputs(input_dir, design)
  plan <- fit_plan()
  fits <- setNames(vector("list", nrow(plan)), plan$fit_id)
  for (i in seq_len(nrow(plan))) {
    spec <- plan[i, ]
    eligible <- if (spec$population == "valid_only") input$data[input$data$validity == "valid", ] else input$data
    reference_id <- sub("_(AGQ20|valid)$", "", spec$fit_id)
    start_fit <- fits[[reference_id]]$fit
    fits[[i]] <- fit_analysis(eligible, spec$outcome, spec$model, spec$n_agq, start_fit)
  }
  write_analysis_outputs(input, design, fits, output_dir, input_dir, iterations)
}

write_analysis_outputs <- function(input, design, fits, output_dir, input_dir, iterations,
                                   fit_note = character()) {
  subdirs <- c(observed = "01_observed", paired = "02_paired/01_end_to_end",
               paired_valid = "02_paired/02_valid_only", exact = "03_glmm/01_exact/01_end_to_end",
               agq = "03_glmm/01_exact/02_quadrature", exact_valid = "03_glmm/01_exact/03_valid_only",
               partial = "03_glmm/02_partial_diagnostics", glmm = "03_glmm/03_tables",
               reporting = "04_reporting", manuscript = "05_manuscript")
  path <- function(dir, filename = "") file.path(output_dir, subdirs[[dir]], filename)
  for (directory in names(subdirs)) {
    target <- file.path(output_dir, subdirs[[directory]])
    if (!dir.exists(target) && !dir.create(target, recursive = TRUE)) stop("Could not create ", target)
  }
  write_table <- function(table, dir, filename) {
    write_result_table(table, path(dir, filename), design)
  }

  data <- input$data
  conditions <- condition_scores(data, design, input$reference)
  valid <- data[data$validity == "valid", ]
  valid_conditions <- condition_scores(valid, design)
  rates <- validity_rates(data, input$reference, design)
  message(nlevels(data$case_id), " cases, ", nrow(data), " responses, ", sum(rates$n_invalid), " invalid.")
  paired <- paired_results(data, design, iterations)
  paired_valid <- paired_valid_comparisons(data, paired$comparisons, iterations)
  paired_scope <- merge(paired$comparisons, paired_valid, by = c("prompt_variant", "llm", "outcome",
                         "prompt_id", "reference_prompt_id"), suffixes = c("_end_to_end", "_valid_pairs"))
  paired_scope$change_delta_pp <- paired_scope$delta_pp_valid_pairs - paired_scope$delta_pp_end_to_end
  case_scores <- rowsum(data$partial_correct, data$case_id)
  cases <- data.frame(n_cases = nrow(case_scores), conditions_per_case = length(LLMS) * nrow(design),
                      always_partial_match = sum(case_scores == length(LLMS) * nrow(design)),
                      never_partial_match = sum(case_scores == 0L))
  cases$sometimes_partial_match <- cases$n_cases - cases$always_partial_match - cases$never_partial_match

  write_table(conditions, "observed", "condition_scores_ci.csv")
  write_table(valid_conditions, "observed", "condition_scores_valid_only_ci.csv")
  write_table(rates, "observed", "invalid_response_rates.csv")
  write_table(paired$comparisons, "paired", "paired_differences_vs_original.csv")
  write_table(paired$endpoint_gap, "paired", "paired_endpoint_gap.csv")
  write_table(paired$transitions, "paired", "paired_match_transitions.csv")
  write_table(paired$identical_outcomes, "paired", "identical_outcomes.csv")
  write_table(paired_scope, "paired_valid", "paired_validity_sensitivity.csv")
  bars <- plot_condition_scores(conditions, path("observed"))
  plot_invalidity(rates, path("observed", "invalid_response_rates.tiff"))
  paired_plot <- plot_paired_differences_ggplot(paired$comparisons,
                                                path("paired", "paired_exact_partial_differences_ggplot.tiff"))
  save_manuscript_figure(bars, paired_plot, path("manuscript"))
  plot_paired_secondary(paired, path("paired"))
  plot_paired_differences_ggplot(paired_valid, path("paired_valid", "paired_valid_only_differences.tiff"), valid_only = TRUE)

  plan <- fit_plan()
  if (!setequal(names(fits), plan$fit_id)) stop("Fit collection does not match the analysis plan.")
  lrt <- compare_random_effects(fits$A_exact$fit, fits$A_exact_nested$fit)
  primary <- lrt$primary_model[[1L]]
  plan$is_primary <- with(plan, model == primary & outcome == "correct" & population == "end_to_end" & n_agq == 1L)
  collect <- function(field, include = rep(TRUE, nrow(plan))) {
    do.call(rbind, lapply(which(include), function(i) {
      spec <- plan[i, c("fit_id", "population", "n_agq", "is_primary")]
      fit_results <- fits[[spec$fit_id]][[field]]
      cbind(spec[rep(1L, nrow(fit_results)), , drop = FALSE], fit_results)
    }))
  }
  probabilities <- collect("probabilities")
  is_factorial <- plan$model == "B_factorial"
  original <- collect("comparisons", !is_factorial)
  factorial <- collect("comparisons", is_factorial)
  diagnostics <- collect("diagnostics")
  tests <- collect("joint_tests")
  write_table(diagnostics, "glmm", "glmm_diagnostics.csv")
  write_table(probabilities, "glmm", "glmm_probabilities.csv")
  write_table(collect("effects"), "glmm", "glmm_fixed_effects.csv")
  write_table(tests, "glmm", "glmm_joint_tests.csv")
  write_table(original, "glmm", "glmm_vs_original.csv")
  write_table(factorial, "glmm", "glmm_factorial_contrasts.csv")
  write_table(lrt, "glmm", "glmm_random_effects_lrt.csv")
  write_table(cases, "partial", "partial_case_consistency.csv")

  observed <- rbind(data.frame(population = "end_to_end", conditions),
                    data.frame(population = "valid_only", valid_conditions))
  calibration <- calibration_results(probabilities, observed)
  write_table(calibration$cells, "glmm", "glmm_calibration_cells.csv")
  write_table(calibration$summary, "glmm", "glmm_calibration_summary.csv")

  ref_a <- subset(original, fit_id == "A_exact")
  ref_b <- subset(factorial, fit_id == "B_exact")
  original_keys <- c("model", "llm", "contrast")
  factorial_keys <- c("model", "llm", "factor", "stratum", "contrast")
  agq_a <- sensitivity_contrasts(ref_a, subset(original, fit_id == "A_exact_AGQ20"), original_keys)
  agq_b <- sensitivity_contrasts(ref_b, subset(factorial, fit_id == "B_exact_AGQ20"), factorial_keys)
  valid_a <- sensitivity_contrasts(subset(original, population == "end_to_end" & outcome == "correct" & n_agq == 1L),
                                    subset(original, population == "valid_only"), original_keys)
  valid_b <- sensitivity_contrasts(ref_b, subset(factorial, fit_id == "B_exact_valid"), factorial_keys)
  write_table(agq_a, "agq", "glmm_quadrature_a.csv")
  write_table(agq_b, "agq", "glmm_quadrature_b.csv")
  write_table(valid_a, "exact_valid", "glmm_validity_a.csv")
  write_table(valid_b, "exact_valid", "glmm_validity_b.csv")

  laplace <- function(table, endpoint) subset(table, outcome == endpoint & population == "end_to_end" & n_agq == 1L)
  for (endpoint in OUTCOMES) {
    exact <- endpoint == "correct"
    output <- if (exact) "exact" else "partial"
    plot_glmm_results(laplace(original, endpoint), laplace(factorial, endpoint), laplace(probabilities, endpoint),
                       path(output), endpoint, primary_model = if (exact) primary else "A_prompt_by_llm",
                       context = if (exact) "End-to-end accuracy" else "Exploratory model diagnostics")
    plot_glmm_calibration(subset(calibration$cells, outcome == endpoint),
                          path(output, "glmm_calibration.tiff"), endpoint)
  }
  plot_sensitivity_contrasts(agq_a, path("agq", "glmm_quadrature_a.tiff"), "Laplace", "AGQ 20",
                             "Exact match | Model A quadrature sensitivity")
  plot_sensitivity_contrasts(subset(valid_a, model == primary), path("exact_valid", "glmm_validity_a.tiff"),
                             "End-to-end", "Valid responses", "Exact match | Validity sensitivity")

  plot_sensitivity_contrasts(agq_b, path("agq", "glmm_quadrature_b.tiff"), "Laplace", "AGQ 20",
                             "Exact match | Model B quadrature sensitivity", factorial = TRUE)
  plot_sensitivity_contrasts(valid_b, path("exact_valid", "glmm_validity_b.tiff"),
                             "End-to-end", "Valid responses",
                             "Exact match | Model B validity sensitivity", factorial = TRUE)

  index <- analysis_output_index(subdirs, conditions, paired, paired_scope, rates, cases, lrt,
                                 probabilities, original, factorial, diagnostics, calibration$summary,
                                 agq_a, agq_b, valid_a, valid_b)
  if (anyDuplicated(index$Datei)) stop("Duplicate output paths in the report index.")
  write_output_index(index, path("reporting", "glmm_output_index.csv"))
  saveRDS(lapply(fits, `[[`, "fit"), path("reporting", "glmm_models.rds"))

  writeLines(c(
    paste("Input directory:", normalizePath(input_dir)),
    paste("Case bootstrap replicates:", iterations, "(seed 20261112; valid pairs use 20261113)"),
    fit_note,
    "Deviation from the analysis plans: they specify valid responses for the main analysis.",
    "Plans: Vorbereitung/chatgpt_vorschlag_ablation_analysis.docx and Vorbereitung/Analyseplan_GLMM_Accuracy_Gewinne_aktualisiert-1.docx.",
    "The revised primary analysis measures end-to-end Exact match accuracy. Invalid responses are failures.",
    "This estimand measures the ability to produce a valid and correct code across all submitted cases.",
    "Valid-only Exact match GLMMs and observed accuracies use only valid responses per condition.",
    "Paired valid-only contrasts require valid responses under both prompts for that case and LLM.",
    "Validity can be affected by the prompt. Valid-only results describe a selected population and are a sensitivity analysis.",
    "Confidence intervals are pointwise. Paired Holm families cover 18 tests per endpoint or 18 tests for the end-to-end endpoint gap.",
    "GLMM Holm adjustment applies separately to conditional Wald contrasts for each fit. Joint Wald tests are unadjusted.",
    "Conditional probabilities and contrasts set all random intercepts to zero. Odds ratios are conditional.",
    "Population-averaged predictions integrate over fitted independent Gaussian random intercepts.",
    "Marginal delta-method intervals hold the estimated random-intercept variances fixed.",
    "Calibration compares fitted probabilities against observed rates in the same cells and eligible population.",
    "Same-sample Laplace LRT compares the two Exact match Model A random-effect structures.",
    "A 50:50 point-mass/chi-square reference approximates the null for one added variance on the boundary.",
    "The LRT table reports log10(p) because the boundary-adjusted p-value can underflow in the p-value column.",
    paste("Primary Exact match specification (Laplace):", primary),
    "AGQ 20 is an Exact match sensitivity for scalar-intercept Models A and B. It does not refit the two-intercept model.",
    "Likelihood values from different quadrature approximations are not compared.",
    "Partial match GLMMs are exploratory diagnostics because extreme variance, near-saturation and in-sample miscalibration limit interpretation.",
    "These checks cannot isolate Gaussian random-effect misspecification from the Laplace approximation or other causes.",
    "The directly observed Partial match analyses are retained. Identical response indicators do not establish identical original codes.",
    "ICD-10 accuracy ceilings from RAG paper v2.docx: Exact match 60-79% and Partial match 81-94% (95% intervals).",
    "Numeric estimates are formatted to two decimals at export. Small p-values use two-decimal scientific notation.",
    "", capture.output(sessionInfo())
  ), path("reporting", "session_info.txt"))
  if (!all(file.exists(file.path(output_dir, index$Datei)))) stop("The report index contains missing outputs.")
  message("Results written to ", normalizePath(output_dir))
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
