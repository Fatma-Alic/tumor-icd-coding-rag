#!/usr/bin/env Rscript

# Paired main analysis of the fully crossed RAG experiment.
# The manuscript figure requires ggplot2 (including its gtable dependency).
# Rscript main_analysis_paired.R [project_dir] [bootstrap_replicates]
# Includes one-factor contrasts, LLM configuration contrasts and the LLM-by-PEFT interaction.

DEFAULT_BOOTSTRAP_REPLICATES <- 5000L
TASKS <- c(ICD10 = "ICD-10-GM", ICDO = "ICD-O-3 topography")
OUTCOMES <- c(correct = "Exact match", partial_correct = "Partial match")
FACTORS <- c("embedding_id", "method", "llm", "finetuned")
METHODS <- c(semantic_search = "Similarity search", classification = "Classification head")
LLMS <- c(`Llama-3.1-8B` = "Llama 3.1 8B", `Llama-3.3-70B` = "Llama 3.3 70B")
TUNING <- setNames(c("Base", "PEFT"), c("0", "1"))
EMBEDDINGS <- c(
  `Qwen/Qwen3-Embedding-8B` = "Qwen3-Embedding-8B",
  `jinaai/jina-embeddings-v3` = "jina-embeddings-v3",
  `intfloat/multilingual-e5-large-instruct` = "mE5",
  `mixedbread-ai/deepset-mxbai-embed-de-large-v1` = "deepset-mxbai-embed",
  `nomic-ai/nomic-embed-text-v2-moe` = "Nomic-Embed-v2",
  `permediq/SapBERT-DE` = "SapBERT-DE",
  `jinaai/jina-embeddings-v2-base-de` = "jina-embeddings-v2",
  `Parallia/Fairly-Multilingual-ModernBERT-Embed-BE-DE` = "ModernBERT",
  `GerMedBERT/medbert-512` = "medBERT.de"
)

read_export <- function(path, columns) {
  if (!file.exists(path)) stop("Missing input file: ", path)
  data <- read.csv(path, sep = ";", colClasses = "character", check.names = FALSE,
                   fileEncoding = "UTF-8-BOM", fill = FALSE)
  if (!nrow(data) || anyDuplicated(names(data))) stop("Empty export or duplicate columns: ", path)
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop(path, " is missing: ", paste(missing, collapse = ", "))
  data[columns]
}

cell_key <- function(data) with(data, paste(embedding_id, method, llm, finetuned))

read_inputs <- function(input_dir, task) {
  lookup <- read_export(file.path(input_dir, paste0("embedding_ids_", task, ".csv")),
                        c("embedding_id", "embedding"))
  if (anyNA(lookup) || any(!nzchar(trimws(lookup$embedding_id))) ||
      anyDuplicated(lookup$embedding_id) || anyDuplicated(lookup$embedding) ||
      !setequal(lookup$embedding, names(EMBEDDINGS))) {
    stop(task, ": expected a one-to-one mapping of the nine prespecified embeddings.")
  }
  lookup <- lookup[match(names(EMBEDDINGS), lookup$embedding), , drop = FALSE]
  design <- expand.grid(embedding_id = lookup$embedding_id, method = names(METHODS),
                        llm = names(LLMS), finetuned = names(TUNING), stringsAsFactors = FALSE)
  design$embedding <- lookup$embedding[match(design$embedding_id, lookup$embedding_id)]
  design$embedding_label <- unname(EMBEDDINGS[design$embedding])
  design$method_label <- unname(METHODS[design$method])
  design$llm_label <- unname(LLMS[design$llm])
  design$finetuned_label <- unname(TUNING[design$finetuned])
  design$configuration_id <- sprintf("RAG%02d", seq_len(nrow(design)))
  design$llm_configuration <- paste(design$llm_label, design$finetuned_label)

  file <- function(kind) file.path(input_dir, paste0("glmm_embedding_", kind, "_", task, ".csv"))
  outcomes <- names(OUTCOMES)
  key <- c("case_id", FACTORS)
  raw <- read_export(file("data"), c(key, outcomes))
  if (anyNA(raw[key]) || any(!nzchar(trimws(raw$case_id))) || anyDuplicated(raw[key])) {
    stop(task, ": missing/empty keys or duplicate case x configuration rows.")
  }
  cases <- sort(unique(raw$case_id), method = "radix")
  config <- match(cell_key(raw), cell_key(design))
  if (length(cases) < 2L || anyNA(config) || nrow(raw) != length(cases) * nrow(design)) {
    stop(task, ": expected each case in every one of the 72 RAG configurations.")
  }
  if (!all(as.matrix(raw[outcomes]) %in% c("0", "1"))) {
    stop(task, ": both match indicators must be nonmissing 0/1 values.")
  }
  if (any(raw$correct == "1" & raw$partial_correct == "0")) {
    stop(task, ": every exact match must also be a partial match.")
  }
  indices <- cbind(match(raw$case_id, cases), config)
  scores <- lapply(raw[outcomes], function(outcome) {
    result <- matrix(NA_integer_, nrow = length(cases), ncol = nrow(design))
    result[indices] <- as.integer(outcome)
    result
  })
  if (any(vapply(scores, anyNA, logical(1)))) stop(task, ": incomplete case alignment.")

  summary_columns <- c("n", outcomes, "accuracy", "accuracy_ci_low", "accuracy_ci_high",
                       "partial_accuracy", "partial_accuracy_ci_low", "partial_accuracy_ci_high")
  reference <- read_export(file("summary"), c(FACTORS, "embedding", summary_columns))
  summary_key <- cell_key(reference)
  if (anyDuplicated(summary_key) || !setequal(summary_key, cell_key(design))) {
    stop(task, ": the summary export must contain the same 72 distinct configurations.")
  }
  reference <- reference[match(cell_key(design), summary_key), , drop = FALSE]
  if (!identical(design$embedding, reference$embedding)) stop(task, ": embedding labels disagree.")
  reference[summary_columns] <- lapply(reference[summary_columns], as.numeric)
  if (any(!is.finite(as.matrix(reference[summary_columns])))) stop(task, ": invalid summary values.")
  list(design = design, scores = scores, reference = reference)
}

condition_scores <- function(input, task) {
  outputs <- lapply(names(OUTCOMES), function(outcome) {
    y <- input$scores[[outcome]]
    n <- nrow(y)
    hits <- colSums(y)
    cp <- t(vapply(hits, function(k) binom.test(k, n)$conf.int[1:2], numeric(2)))
    rates <- cbind(hits / n, cp)
    prefix <- if (outcome == "correct") "accuracy" else "partial_accuracy"
    ref_rates <- as.matrix(input$reference[paste0(prefix, c("", "_ci_low", "_ci_high"))])
    if (any(input$reference$n != n) || any(input$reference[[outcome]] != hits) ||
        any(abs(rates - ref_rates) > 0.000050001)) {
      stop(task, ": exported counts, accuracies or Clopper-Pearson intervals disagree for ", outcome)
    }
    data.frame(input$design, outcome = OUTCOMES[[outcome]], n_cases = n, n_correct = hits,
               accuracy_pct = 100 * rates[, 1], cp_lower_pct = 100 * rates[, 2],
               cp_upper_pct = 100 * rates[, 3])
  })
  do.call(rbind, outputs)
}

contrast_design <- function(design) {
  # Match each alternative cell to a reference cell at the same remaining levels.
  compare <- function(family, factor_fields, alternative, reference, alt_label, ref_label) {
    levels_match <- function(levels) Reduce(`&`, Map(`==`, design[factor_fields], levels))
    left <- which(levels_match(alternative))
    right <- design[left, FACTORS, drop = FALSE]
    for (j in seq_along(factor_fields)) right[[factor_fields[j]]] <- reference[j]
    data.frame(family, alternative = alt_label, reference = ref_label,
               left, right = match(cell_key(right), cell_key(design)))
  }
  embeddings <- unique(design[c("embedding_id", "embedding_label")])
  contrasts <- lapply(seq.int(2L, nrow(embeddings)), function(i) {
    compare("embedding", "embedding_id", embeddings$embedding_id[i], embeddings$embedding_id[1L],
            embeddings$embedding_label[i], embeddings$embedding_label[1L])
  })
  contrasts <- c(contrasts, list(
    compare("retrieval", "method", "classification", "semantic_search", METHODS[[2L]], METHODS[[1L]]),
    compare("llm", "llm", names(LLMS)[2L], names(LLMS)[1L], LLMS[[2L]], LLMS[[1L]]),
    compare("finetuning", "finetuned", "1", "0", TUNING[[2L]], TUNING[[1L]])
  ))
  configs <- unique(design[c("llm", "finetuned", "llm_configuration")])
  configs <- configs[order(match(configs$llm, names(LLMS)), match(configs$finetuned, names(TUNING))), ]
  compare_llm <- function(alternative, reference) {
    compare("llm_configuration", c("llm", "finetuned"), unlist(configs[alternative, 1:2]),
            unlist(configs[reference, 1:2]), configs$llm_configuration[alternative],
            configs$llm_configuration[reference])
  }
  llm_contrasts <- list(
    peft_at_8b = compare_llm(2L, 1L),
    model_at_base = compare_llm(3L, 1L),
    model_and_peft = compare_llm(4L, 1L),
    peft_at_70b = compare_llm(4L, 3L),
    model_at_peft = compare_llm(4L, 2L)
  )
  contrasts <- c(contrasts, unname(llm_contrasts))
  main <- data.frame(contrast_id = sprintf("C%02d", seq_along(contrasts)),
                     do.call(rbind, lapply(contrasts, function(x) x[1L, c("family", "alternative", "reference")])),
                     n_matched_config_pairs = vapply(contrasts, nrow, integer(1)))
  context <- do.call(rbind, Map(function(x, id) data.frame(contrast_id = id, x),
                                contrasts, main$contrast_id))
  if (anyNA(context$right) || any(context$left == context$right)) stop("Invalid matching design.")
  llm_ids <- setNames(tail(main$contrast_id, length(llm_contrasts)), names(llm_contrasts))
  peft_effects <- llm_ids[c("peft_at_70b", "peft_at_8b")]
  list(main = main, context = context, peft_effects = peft_effects)
}

bootstrap_cell_counts <- function(scores, iterations, seed) {
  # One multinomial weight vector per replicate resamples whole diagnoses.
  # The same weights are applied to all configurations and both endpoints.
  set.seed(seed, kind = "Mersenne-Twister", sample.kind = "Rejection")
  y <- do.call(cbind, scores)
  n <- nrow(y)
  draws <- matrix(NA_real_, nrow = iterations, ncol = ncol(y))
  for (start in seq.int(1L, iterations, by = 250L)) {
    rows <- start:min(start + 249L, iterations)
    weights <- rmultinom(length(rows), size = n, prob = rep(1, n))
    draws[rows, ] <- crossprod(weights, y)
  }
  n_cells <- ncol(scores[[1L]])
  setNames(lapply(seq_along(scores), function(i) {
    draws[, (i - 1L) * n_cells + seq_len(n_cells), drop = FALSE]
  }), names(scores))
}

bootstrap_inference <- function(observed_sum, bootstrap_sum, denominator) {
  ci <- quantile(bootstrap_sum, c(0.025, 0.975), names = FALSE, type = 7)
  # Center the paired statistic at H0, working in integer count units to retain ties.
  extreme <- sum(abs(bootstrap_sum - observed_sum) >= abs(observed_sum))
  c(delta_pp = 100 * observed_sum / denominator, lower_pp = 100 * ci[1] / denominator,
    upper_pp = 100 * ci[2] / denominator, bootstrap_tail_draws = extreme,
    p_bootstrap = (1 + extreme) / (1 + length(bootstrap_sum)))
}

paired_results <- function(input, contrasts, draws) {
  main <- contrasts$main
  ctx <- contrasts$context
  groups <- split(seq_len(nrow(ctx)), factor(ctx$contrast_id, levels = main$contrast_id))
  at_70b <- groups[[contrasts$peft_effects[["peft_at_70b"]]]]
  at_8b <- groups[[contrasts$peft_effects[["peft_at_8b"]]]]
  context_key <- function(rows) with(input$design[ctx$left[rows], ], paste(embedding_id, method))
  if (!length(at_70b) || !identical(context_key(at_70b), context_key(at_8b))) {
    stop("The PEFT interaction requires matched embedding and retrieval contexts at both LLMs.")
  }
  by_outcome <- lapply(names(OUTCOMES), function(outcome) {
    y <- input$scores[[outcome]]
    n <- nrow(y)
    alt <- y[, ctx$left, drop = FALSE]
    ref <- y[, ctx$right, drop = FALSE]
    difference <- alt - ref
    observed <- colSums(difference)
    b <- draws[[outcome]][, ctx$left, drop = FALSE] - draws[[outcome]][, ctx$right, drop = FALSE]
    estimate <- function(groups) {
      as.data.frame(t(vapply(groups, function(idx) {
        bootstrap_inference(sum(observed[idx]), rowSums(b[, idx, drop = FALSE]), n * length(idx))
      }, numeric(5))))
    }
    simple <- cbind(ctx, outcome = OUTCOMES[[outcome]], n_cases = n,
                    alternative_pct = 100 * colMeans(alt), reference_pct = 100 * colMeans(ref),
                    gained = colSums(difference == 1L), lost = colSums(difference == -1L),
                    both_correct = colSums(alt == 1L & ref == 1L),
                    both_incorrect = colSums(alt == 0L & ref == 0L),
                    estimate(as.list(seq_len(nrow(ctx)))))
    simple$p_holm <- ave(simple$p_bootstrap, simple$family, FUN = function(p) p.adjust(p, "holm"))
    simple$holm_family_size <- ave(seq_len(nrow(simple)), simple$family, FUN = length)

    left <- input$design[ctx$left, c("configuration_id", FACTORS, "embedding_label", "method_label",
                                   "llm_label", "finetuned_label", "llm_configuration")]
    right <- input$design[ctx$right, names(left)]
    names(left) <- paste0("alternative_", names(left))
    names(right) <- paste0("reference_", names(right))
    simple <- cbind(simple[, setdiff(names(simple), c("left", "right"))], left, right)

    main_result <- cbind(main, outcome = OUTCOMES[[outcome]], n_cases = n,
                         alternative_pct = vapply(groups, function(idx) 100 * mean(alt[, idx]), numeric(1)),
                         reference_pct = vapply(groups, function(idx) 100 * mean(ref[, idx]), numeric(1)),
                         estimate(groups))
    # Each interaction draw subtracts the two PEFT effects on the same resampled diagnoses.
    interaction <- bootstrap_inference(sum(observed[at_70b] - observed[at_8b]),
                                       rowSums(b[, at_70b, drop = FALSE] - b[, at_8b, drop = FALSE]),
                                       n * length(at_70b))
    interaction_result <- data.frame(contrast_id = sprintf("C%02d", nrow(main) + 1L),
                                     family = "interaction", alternative = "PEFT effect at 70B",
                                     reference = "PEFT effect at 8B", n_matched_config_pairs = NA_integer_,
                                     outcome = OUTCOMES[[outcome]], n_cases = n,
                                     alternative_pct = NA_real_, reference_pct = NA_real_, t(interaction))
    main_result <- rbind(main_result, interaction_result)
    main_result$p_holm <- p.adjust(main_result$p_bootstrap, "holm")
    main_result$holm_family_size <- nrow(main_result)
    list(main = main_result, context = simple)
  })
  list(main = do.call(rbind, lapply(by_outcome, `[[`, "main")),
       context = do.call(rbind, lapply(by_outcome, `[[`, "context")))
}

# ---- Figures ----------------------------------------------------------------

contrast_labels <- function(data) {
  with(data, paste(alternative, ifelse(family == "interaction", "minus", "vs"), reference))
}

INK <- "#183247"
MUTED <- "#506477"
GRID <- "#DDE5ED"
LLM_COLORS <- c("#007998", "#AD4F22")
ACCURACY_COLORS <- colorRampPalette(c("#F5F8FB", "#78ABC1", "#123B5A"))(201)
DELTA_COLORS <- colorRampPalette(c("#A04321", "#F7F9FB", "#116984"))(201)

figure_heading <- function(title, subtitle, footer) {
  mtext(title, side = 3, outer = TRUE, line = 2.15, adj = 0, font = 2, cex = 1.28, col = INK)
  mtext(subtitle, side = 3, outer = TRUE, line = 0.65, adj = 0, cex = 0.88, col = MUTED)
  mtext(footer, side = 1, outer = TRUE, line = 0.8, adj = 0, cex = 0.81, col = MUTED)
}

heat_panel <- function(values, rows, columns, palette, limits, signed = FALSE, show_rows = TRUE) {
  stopifnot(nrow(values) == length(rows), ncol(values) == length(columns), !anyNA(values))
  x <- rep(seq_along(columns), each = length(rows))
  y <- rep(rev(seq_along(rows)), times = length(columns))
  index <- 1L + round((length(palette) - 1L) * (values - limits[1]) / diff(limits))
  fill <- palette[index]
  rgb <- col2rgb(fill) / 255
  luminance <- colSums(ifelse(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)^2.4) *
                        c(0.2126, 0.7152, 0.0722))
  plot.new()
  plot.window(c(0.5, length(columns) + 0.5), c(0.5, length(rows) + 0.5), xaxs = "i", yaxs = "i")
  rect(x - 0.5, y - 0.5, x + 0.5, y + 0.5, col = fill, border = "white", lwd = 1.4)
  format_value <- if (signed) "%+.1f" else "%.1f"
  rounded <- round(values, 1L)
  labels <- ifelse(rounded == 0, "0.0", sprintf(format_value, rounded))
  text(x, y, labels, col = ifelse(luminance < 0.23, "white", INK), cex = 0.82)
  axis(1, at = seq_along(columns), labels = columns, tick = FALSE, line = 0.1,
       cex.axis = 0.84, col.axis = INK, gap.axis = -1)
  if (show_rows) axis(2, at = rev(seq_along(rows)), labels = rows, tick = FALSE, las = 1,
                      cex.axis = 0.87, col.axis = INK)
}

heat_legend <- function(palette, limits, ticks) {
  plot.new()
  plot.window(c(0, 1), limits, xaxs = "i", yaxs = "i")
  edges <- seq(limits[1], limits[2], length.out = length(palette) + 1L)
  rect(0.24, head(edges, -1L), 0.57, tail(edges, -1L), col = palette, border = NA)
  axis(4, at = ticks, las = 1, pos = 0.57, cex.axis = 0.83, col = GRID, col.axis = INK, tck = -0.12)
}

matrix_by_label <- function(values, row, column, rows, columns) {
  indices <- cbind(match(row, rows), match(column, columns))
  stopifnot(!anyNA(indices), !anyDuplicated(data.frame(indices)))
  result <- matrix(NA_real_, nrow = length(rows), ncol = length(columns))
  result[indices] <- values
  result
}

plot_accuracy_matrix <- function(scores, task) {
  layout(matrix(c(1, 2, 5, 3, 4, 5), ncol = 3, byrow = TRUE), widths = c(1.37, 1, 0.15))
  par(oma = c(2.2, 0.8, 4.1, 1.8), family = "sans", mgp = c(1.8, 0.65, 0))
  embeddings <- unname(EMBEDDINGS)
  configs <- as.vector(t(outer(unname(LLMS), unname(TUNING), paste)))
  labels <- c("8B\nBase", "8B\nPEFT", "70B\nBase", "70B\nPEFT")
  for (outcome in OUTCOMES) {
    for (method in names(METHODS)) {
      d <- scores[scores$outcome == outcome & scores$method == method, ]
      show_rows <- method == names(METHODS)[1L]
      par(mar = c(3.1, if (show_rows) 9.3 else 0.6, 2, 0.7))
      values <- matrix_by_label(d$accuracy_pct, d$embedding_label, d$llm_configuration, embeddings, configs)
      heat_panel(values, embeddings, labels, ACCURACY_COLORS, c(0, 100), show_rows = show_rows)
      title(paste(outcome, METHODS[[method]], sep = "  |  "), adj = 0, cex.main = 1, col.main = INK)
    }
  }
  par(mar = c(3.1, 0, 2, 1.8))
  heat_legend(ACCURACY_COLORS, c(0, 100), seq(0, 100, 20))
  figure_heading(paste(task, " |  Observed accuracy"),
                 "All 72 configurations, faceted by endpoint and retrieval method",
                 "Cell values show accuracy (%). The same 0-100% color scale applies to every panel.")
}

plot_main_forest <- function(results, task) {
  layout(matrix(1:3, nrow = 1), widths = c(0.95, 1, 1))
  par(oma = c(2.1, 0.8, 4.1, 0.9), family = "sans", mgp = c(1.8, 0.52, 0))
  keys <- results[results$outcome == OUTCOMES[1L], ]
  # Leave extra space between the reference groups while preserving input order.
  position <- seq_len(nrow(keys)) + 0.55 * (match(keys$family, unique(keys$family)) - 1L)
  y <- max(position) - position + 1
  bounds <- c(0.28, max(y) + 0.75)
  labels <- contrast_labels(keys)
  limits <- c(min(-5, floor(min(results$lower_pp) / 5) * 5),
              max(30, ceiling(max(results$upper_pp) / 5) * 5))
  ticks <- seq(limits[1], limits[2], by = 5)
  par(mar = c(3.3, 0.2, 2.2, 0.2))
  plot.new()
  plot.window(c(0, 1), bounds, yaxs = "i")
  text(0, y, labels, adj = 0, col = INK, cex = 0.84)
  title("Comparison", adj = 0, cex.main = 1, col.main = INK)
  for (i in seq_along(OUTCOMES)) {
    d <- results[results$outcome == OUTCOMES[i], ]
    par(mar = c(3.3, 0.7, 2.2, 1.1))
    plot.new()
    plot.window(limits, bounds, xaxs = "i", yaxs = "i")
    abline(v = ticks, col = GRID)
    abline(v = 0, lty = 2, col = MUTED)
    segments(d$lower_pp, y, d$upper_pp, y, col = LLM_COLORS[i], lwd = 1.65)
    points(d$delta_pp, y, pch = 19, cex = 0.83, col = LLM_COLORS[i])
    axis(1, at = ticks, col = GRID, col.axis = INK, cex.axis = 0.88)
    title(OUTCOMES[i], adj = 0, cex.main = 1, col.main = INK)
    mtext("Accuracy difference (pp)", side = 1, line = 2.05, col = INK, cex = 0.88)
  }
  figure_heading(paste(task, " |  Paired accuracy differences"),
                 "Alternative minus reference, averaged equally over matched configurations",
                 "Dots show differences in percentage points (pp). Lines show pointwise 95% paired bootstrap intervals.")
}

plot_accuracy_profiles <- function(scores, task) {
  layout(matrix(1:4, nrow = 2, byrow = TRUE), widths = c(1.34, 1))
  par(oma = c(3.25, 0.8, 4.1, 0.9), family = "sans", mgp = c(1.8, 0.55, 0))
  embeddings <- unname(EMBEDDINGS)
  y <- rev(seq_along(embeddings))
  for (outcome in OUTCOMES) {
    for (method in names(METHODS)) {
      d <- scores[scores$outcome == outcome & scores$method == method, ]
      show_rows <- method == names(METHODS)[1L]
      par(mar = c(2.25, if (show_rows) 9.3 else 0.6, 2, 1.0))
      plot.new()
      plot.window(c(0, 100), c(0.54, length(y) + 0.46), xaxs = "i", yaxs = "i")
      abline(v = seq(0, 100, by = 20), h = y, col = GRID)
      for (i in seq_along(LLMS)) {
        model <- d[d$llm == names(LLMS)[i], ]
        base <- model[model$finetuned == "0", ]
        peft <- model[model$finetuned == "1", ]
        peft <- peft[match(base$embedding_label, peft$embedding_label), ]
        yy <- y[match(base$embedding_label, embeddings)] + c(0.20, -0.20)[i]
        y_base <- yy + 0.07
        y_peft <- yy - 0.07
        segments(base$accuracy_pct, y_base, peft$accuracy_pct, y_peft, col = LLM_COLORS[i], lwd = 1.0)
        segments(base$cp_lower_pct, y_base, base$cp_upper_pct, y_base, col = LLM_COLORS[i], lwd = 1.5)
        segments(peft$cp_lower_pct, y_peft, peft$cp_upper_pct, y_peft, col = LLM_COLORS[i], lwd = 1.5)
        points(base$accuracy_pct, y_base, pch = 21, bg = "white", col = LLM_COLORS[i], cex = 0.80)
        points(peft$accuracy_pct, y_peft, pch = 19, col = LLM_COLORS[i], cex = 0.80)
      }
      axis(1, at = seq(0, 100, 20), col = GRID, col.axis = INK, cex.axis = 0.84)
      if (show_rows) axis(2, at = y, labels = embeddings, las = 1, tick = FALSE, cex.axis = 0.87, col.axis = INK)
      title(paste(outcome, METHODS[[method]], sep = "  |  "), adj = 0, cex.main = 1, col.main = INK)
    }
  }
  figure_heading(paste(task, " |  Accuracy profiles"),
                 "Within each model and embedding, a line connects Base and PEFT",
                 "Hollow / solid points show Base / PEFT. Horizontal intervals show 95% Clopper-Pearson limits for accuracy.")
  mtext("Accuracy (%)", side = 1, outer = TRUE, line = -0.05, adj = 1, col = INK, cex = 0.84)
  mtext("Llama 3.1 8B", side = 1, outer = TRUE, line = 1.95, adj = 0, col = LLM_COLORS[1], font = 2, cex = 0.9)
  mtext("Llama 3.3 70B", side = 1, outer = TRUE, line = 1.95, adj = 0.18, col = LLM_COLORS[2], font = 2, cex = 0.9)
}

plot_context_matrix <- function(context, task, outcome) {
  d <- context[context$outcome == outcome & context$family != "llm_configuration", ]
  panels <- c("embedding", "retrieval", "llm", "finetuning")
  layout(matrix(c(1, 2, 5, 3, 4, 5), ncol = 3, byrow = TRUE), widths = c(1.48, 1, 0.13))
  par(oma = c(2.2, 0.8, 4.1, 1.9), family = "sans", mgp = c(1.8, 0.70, 0))
  max_value <- max(5, ceiling(max(abs(d$delta_pp)) / 5) * 5)
  limits <- c(-max_value, max_value)
  embeddings <- unname(EMBEDDINGS)
  header <- c(embedding = "Embedding vs Qwen3-Embedding-8B", retrieval = "Classification head vs similarity search",
              llm = "Llama 3.3 70B vs Llama 3.1 8B", finetuning = "PEFT vs base")
  for (family in panels) {
    p <- d[d$family == family, ]
    method <- ifelse(p$alternative_method == "semantic_search", "Search", "Head")
    llm <- ifelse(p$alternative_llm == names(LLMS)[1], "8B", "70B")
    tuning <- p$alternative_finetuned_label
    rows <- if (family == "embedding") embeddings[-1L] else embeddings
    # Column labels identify the levels held fixed within each comparison.
    columns <- switch(family,
      embedding = paste(method, paste(llm, tuning), sep = "\n"),
      retrieval = paste(llm, tuning, sep = "\n"),
      llm = paste(method, tuning, sep = "\n"),
      finetuning = paste(method, llm, sep = "\n")
    )
    column_levels <- unique(columns)
    column_levels <- column_levels[order(startsWith(column_levels, "Head"),
                                         grepl("70B", column_levels, fixed = TRUE),
                                         grepl("PEFT", column_levels, fixed = TRUE), method = "radix")]
    values <- matrix_by_label(p$delta_pp, p$alternative_embedding_label, columns, rows, column_levels)
    par(mar = c(3.2, if (family %in% c("embedding", "llm")) 9.3 else 8.7, 2, 0.6))
    heat_panel(values, rows, column_levels, DELTA_COLORS, limits, signed = TRUE)
    title(header[[family]], adj = 0, cex.main = 0.98, col.main = INK)
  }
  par(mar = c(3.2, 0, 2, 2))
  heat_legend(DELTA_COLORS, limits, c(-max_value, -max_value / 2, 0, max_value / 2, max_value))
  figure_heading(paste(task, " | ", outcome, "by comparison context"),
                 "Paired differences for individual matched configuration pairs",
                 "Values show alternative minus reference (pp). The color scale is shared within this figure. Intervals and p-values are in the CSV.")
}

plot_llm_configuration_matrix <- function(context, task) {
  base_8b <- paste(LLMS[[1L]], TUNING[[1L]])
  d <- context[context$family == "llm_configuration" & context$reference_llm_configuration == base_8b, ]
  layout(matrix(1:3, nrow = 1), widths = c(1.45, 1, 0.13))
  par(oma = c(2.2, 0.8, 4.1, 1.9), family = "sans", mgp = c(1.8, 0.7, 0))
  max_value <- max(5, ceiling(max(abs(d$delta_pp)) / 5) * 5)
  limits <- c(-max_value, max_value)
  embeddings <- unname(EMBEDDINGS)
  method <- ifelse(d$alternative_method == "semantic_search", "Search", "Head")
  model <- ifelse(d$alternative_llm == names(LLMS)[1L], "8B", "70B")
  d$column <- paste(method, paste(model, d$alternative_finetuned_label), sep = "\n")
  columns <- as.vector(outer(c("Search", "Head"), c("8B PEFT", "70B Base", "70B PEFT"), paste, sep = "\n"))
  columns <- columns[c(1, 3, 5, 2, 4, 6)]
  for (i in seq_along(OUTCOMES)) {
    p <- d[d$outcome == OUTCOMES[i], ]
    show_rows <- i == 1L
    par(mar = c(3.4, if (show_rows) 9.3 else 0.5, 2, 0.9))
    values <- matrix_by_label(p$delta_pp, p$alternative_embedding_label, p$column, embeddings, columns)
    heat_panel(values, embeddings, columns, DELTA_COLORS, limits, signed = TRUE, show_rows = show_rows)
    title(OUTCOMES[i], adj = 0, cex.main = 1, col.main = INK)
  }
  par(mar = c(3.4, 0, 2, 2))
  heat_legend(DELTA_COLORS, limits, seq(-max_value, max_value, length.out = 5L))
  figure_heading(paste(task, " |  LLM configurations vs Llama 3.1 8B Base"),
                 "Paired comparison within each embedding and retrieval method",
                 "Values show alternative minus reference (pp). Intervals and adjusted p-values are in the context results CSV.")
}

save_figures <- function(scores, paired, output_dir, task_label) {
  figures <- list(
    `01_paired_forest` = function() plot_main_forest(paired$main, task_label),
    `02_accuracy_heatmap` = function() plot_accuracy_matrix(scores, task_label),
    `03_accuracy_profiles` = function() plot_accuracy_profiles(scores, task_label),
    `04_context_heatmap_exact` = function() plot_context_matrix(paired$context, task_label, OUTCOMES[1L]),
    `05_context_heatmap_partial` = function() plot_context_matrix(paired$context, task_label, OUTCOMES[2L]),
    `06_llm_configurations_vs_8b_base` = function() plot_llm_configuration_matrix(paired$context, task_label)
  )
  render <- function(device, draw) {
    device()
    on.exit(dev.off())
    draw()
  }
  width <- 12.6
  height <- 7.6
  render(function() pdf(file.path(output_dir, "figures.pdf"), width = width, height = height,
                        paper = "special", title = paste(task_label, "paired RAG analysis")),
         function() for (draw in figures) draw())
  for (name in names(figures)) {
    render(function() png(file.path(output_dir, paste0(name, ".png")), width = width,
                          height = height, units = "in", res = 240, bg = "white", type = "cairo"), figures[[name]])
  }
}

manuscript_forest_data <- function(results) {
  results <- lapply(results, function(data) data[data$family != "interaction", , drop = FALSE])
  keys <- results[["ICD10"]]
  key_fields <- c("contrast_id", "family", "alternative", "reference")
  rows <- keys[keys$outcome == OUTCOMES[[1L]], key_fields]
  categories <- c(embedding = "Embedding", retrieval = "Retrieval\nmethod", llm = "LLM",
                  finetuning = "Fine-tuning", llm_configuration = "LLM\nconfiguration")
  group <- match(rows$family, names(categories))
  position <- seq_len(nrow(rows)) + 0.42 * (group - 1L)
  rows$y <- max(position) - position + 1
  rows$label <- contrast_labels(rows)
  rows$label <- sub("SapBERT-DE", "SapBERT", rows$label, fixed = TRUE)
  rows$label <- sub("Nomic-Embed-v2", "Nomic Embed v2", rows$label, fixed = TRUE)

  scores <- do.call(rbind, lapply(names(TASKS), function(task) {
    data <- results[[task]]
    actual <- data[c(key_fields, "outcome")]
    expected <- rbind(transform(rows[key_fields], outcome = OUTCOMES[[1L]]),
                      transform(rows[key_fields], outcome = OUTCOMES[[2L]]))
    row.names(actual) <- row.names(expected) <- NULL
    if (!identical(actual, expected) || anyDuplicated(rows$contrast_id) || anyNA(group)) {
      stop("Expected the same ordered contrasts for both endpoints and coding systems.")
    }
    data$task <- factor(TASKS[[task]], levels = unname(TASKS))
    data$outcome <- factor(data$outcome, levels = unname(OUTCOMES))
    offsets <- setNames(c(0.19, -0.19), OUTCOMES)
    data$y <- rows$y[match(data$contrast_id, rows$contrast_id)] + offsets[as.character(data$outcome)]
    data
  }))
  groups <- split(rows$y, factor(rows$family, levels = names(categories)), drop = TRUE)
  boundary <- which(diff(group) != 0L)
  xlim <- c(floor(min(0, scores$lower_pp) - 1), ceiling(max(0, scores$upper_pp) + 1))
  ticks <- pretty(xlim, n = 9)
  list(scores = scores, rows = rows, groups = groups, category_labels = categories[names(groups)],
       dividers = (rows$y[boundary] + rows$y[boundary + 1L]) / 2,
       ylim = range(rows$y) + c(-0.58, 0.58), xlim = xlim,
       ticks = ticks[ticks >= xlim[1L] & ticks <= xlim[2L]])
}

draw_manuscript_forest <- function(data) {
  navy <- "#17365D"
  symbols <- setNames(c(19, 23), OUTCOMES)
  plot <- ggplot2::ggplot(data$scores, ggplot2::aes(delta_pp, y)) +
    ggplot2::geom_hline(yintercept = data$dividers, colour = "#E1E4E7", linewidth = 0.45) +
    ggplot2::geom_vline(xintercept = 0, colour = "#6C6C6C", linetype = "dashed", linewidth = 0.48) +
    ggplot2::geom_segment(ggplot2::aes(x = lower_pp, xend = upper_pp, yend = y),
                          colour = navy, linewidth = 0.59, lineend = "round", show.legend = FALSE) +
    ggplot2::geom_point(ggplot2::aes(shape = outcome), colour = navy, size = 1.9, stroke = 0.60,
                        fill = "white") +
    ggplot2::facet_wrap(ggplot2::vars(task), nrow = 1, scales = "fixed") +
    ggplot2::scale_x_continuous(breaks = data$ticks, limits = data$xlim, expand = c(0, 0)) +
    ggplot2::scale_y_continuous(breaks = NULL, limits = data$ylim, expand = c(0, 0)) +
    ggplot2::scale_shape_manual(name = NULL, values = symbols, breaks = unname(OUTCOMES)) +
    ggplot2::guides(shape = ggplot2::guide_legend(override.aes = list(colour = "#252525", size = 2.65))) +
    ggplot2::labs(title = "Paired accuracy differences across RAG configurations",
                  x = "Paired accuracy difference (percentage points)", y = NULL) +
    ggplot2::theme_minimal(base_size = 12, base_family = "sans") +
    ggplot2::theme(
      panel.border = ggplot2::element_rect(colour = "black", fill = NA, linewidth = 0.55),
      panel.grid.major.x = ggplot2::element_line(colour = "#D5D5D5", linewidth = 0.33, linetype = "dotted"),
      panel.grid.major.y = ggplot2::element_blank(), panel.grid.minor = ggplot2::element_blank(),
      panel.spacing.x = grid::unit(1.55, "lines"),
      strip.text = ggplot2::element_text(face = "bold", size = 12, margin = ggplot2::margin(b = 8)),
      axis.ticks.x = ggplot2::element_line(colour = "#515151", linewidth = 0.4),
      axis.ticks.length.x = grid::unit(3, "pt"),
      axis.text.x = ggplot2::element_text(colour = "#252525", size = 11),
      axis.title.x = ggplot2::element_text(margin = ggplot2::margin(t = 7)),
      legend.position = "bottom", legend.box = "horizontal",
      legend.box.background = ggplot2::element_rect(colour = "#CDCDCD", fill = "#FBFBFB", linewidth = 0.35),
      legend.box.margin = ggplot2::margin(2, 9, 2, 9),
      legend.text = ggplot2::element_text(size = 11),
      plot.title = ggplot2::element_text(face = "bold", size = 17, hjust = 0.5,
                                         margin = ggplot2::margin(b = 12)),
      plot.margin = ggplot2::margin(12, 15, 11, 13)
    )

  # Align the category and contrast columns to the same row positions as the panels.
  forest <- ggplot2::ggplotGrob(plot)
  first_panel <- forest$layout[forest$layout$name == "panel-1-1", ]
  strip <- forest$layout[forest$layout$name == "strip-t-1-1", ]
  y <- function(value) grid::unit((value - data$ylim[1L]) / diff(data$ylim), "npc")
  text <- function(label, vertical, size = 11, face = "plain") {
    grid::textGrob(label, x = 0, y = vertical, just = "left",
                   gp = grid::gpar(fontfamily = "sans", fontsize = size, fontface = face, lineheight = 1.08))
  }
  category <- text(data$category_labels, y(vapply(data$groups, mean, numeric(1L))), face = "bold")
  contrast <- text(data$rows$label, y(data$rows$y))
  category_title <- text("Category", grid::unit(0.5, "npc") + grid::unit(4, "pt"), 12, "bold")
  contrast_title <- text("Contrast", grid::unit(0.5, "npc") + grid::unit(4, "pt"), 12, "bold")
  widths <- grid::unit.c(
    max(grid::grobWidth(category), grid::grobWidth(category_title)) + grid::unit(23, "pt"),
    max(grid::grobWidth(contrast), grid::grobWidth(contrast_title)) + grid::unit(15, "pt")
  )
  forest <- gtable::gtable_add_cols(forest, widths, pos = first_panel$l - 1L)
  cols <- first_panel$l + 0:1

  multiple <- data$groups[lengths(data$groups) > 1L]
  top <- y(vapply(multiple, max, numeric(1L)) + 0.40)
  bottom <- y(vapply(multiple, min, numeric(1L)) - 0.40)
  right <- grid::unit(1, "npc") - grid::unit(8, "pt")
  left <- right - grid::unit(4, "pt")
  brackets <- grid::grobTree(grid::segmentsGrob(right, bottom, right, top),
                            grid::segmentsGrob(left, bottom, right, bottom),
                            grid::segmentsGrob(left, top, right, top), gp = grid::gpar(col = "#777777"))
  separators <- grid::segmentsGrob(0, y(data$dividers), 1, y(data$dividers),
                                  gp = grid::gpar(col = "#E1E4E7"))
  forest <- gtable::gtable_add_grob(forest, list(separators, brackets, category, contrast),
    t = first_panel$t, b = first_panel$b, l = cols[c(1L, 1L, 1L, 2L)], r = cols[c(2L, 1L, 1L, 2L)],
    name = c("group-dividers", "group-brackets", "category-labels", "contrast-labels"))
  forest <- gtable::gtable_add_grob(forest, list(category_title, contrast_title),
    t = strip$t, b = strip$b, l = cols, name = c("category-heading", "contrast-heading"))
  title <- forest$layout$name == "title"
  forest$layout$l[title] <- 2L
  forest$layout$r[title] <- length(forest$widths) - 1L
  grid::grid.newpage()
  grid::grid.draw(forest)
}

save_manuscript_forest <- function(results, output_dir) {
  data <- manuscript_forest_data(results)
  if (!dir.exists(output_dir) && !dir.create(output_dir, recursive = TRUE)) stop("Cannot create ", output_dir)
  formats <- c(".svg", ".tiff")
  outputs <- paste0(file.path(output_dir, "paired_accuracy_differences"), formats)
  pending <- vapply(formats, function(ext) tempfile("manuscript-", tmpdir = output_dir, fileext = ext),
                    character(1))
  on.exit(unlink(pending))
  width <- 12
  height <- 7.8
  draw <- function() {
    on.exit(grDevices::dev.off())
    draw_manuscript_forest(data)
  }
  grDevices::svg(pending[[1L]], width = width, height = height, bg = "white")
  draw()
  grDevices::tiff(pending[[2L]], width = width, height = height, units = "in",
                  res = 600, compression = "lzw", bg = "white", type = "cairo")
  draw()
  sizes <- file.info(pending)$size
  if (anyNA(sizes) || any(sizes == 0)) stop("The manuscript SVG or TIFF could not be rendered.")
  if (!all(file.rename(pending, outputs))) stop("Could not update the manuscript SVG or TIFF in ", output_dir)
}

# ---- Output and command line ------------------------------------------------

write_analysis <- function(input, scores, paired, output_dir, task, iterations, seed) {
  subdirs <- file.path(output_dir, c("01_observed", "02_paired", "03_figures"))
  for (dir in subdirs) {
    if (!dir.exists(dir) && !dir.create(dir, recursive = TRUE)) stop("Cannot create ", dir)
  }
  write_result <- function(data, dir, filename) {
    write.csv(data, file.path(subdirs[dir], filename), row.names = FALSE, fileEncoding = "UTF-8")
  }
  write_result(scores, 1L, "configuration_accuracy.csv")
  write_result(paired$main, 2L, "paired_main_contrasts.csv")
  write_result(paired$context, 2L, "paired_context_contrasts.csv")
  save_figures(scores, paired, subdirs[3L], TASKS[[task]])

  counts <- with(subset(paired$context, outcome == OUTCOMES[1L]), table(family))
  writeLines(c(
    TASKS[[task]],
    paste(nrow(input$scores[[1L]]), "diagnoses;", nrow(input$design), "RAG configurations per diagnosis."),
    "The design and case-level correctness indicators were checked against the exported counts, rates and Clopper-Pearson intervals.",
    "Exact match is primary. Partial match is secondary and uses the exported indicator.",
    "All exported cases are included. The export has no validity flag or predicted/reference codes.",
    "Separate valid-response analyses, verification of invalid output coding and F1 are unavailable from these inputs.",
    "Scope: RAG configurations in the full factorial grid. Word2Vec and embedding-only runs are absent from this export.",
    "No mixed-effects models are fitted.",
    "",
    "One-factor contrasts: eight embeddings vs Qwen, Classification head vs Similarity search, Llama 3.3 70B vs Llama 3.1 8B, and PEFT vs Base.",
    "LLM configuration contrasts: Llama 3.1 8B PEFT, Llama 3.3 70B Base and Llama 3.3 70B PEFT, each vs Llama 3.1 8B Base.",
    "Two further LLM configuration contrasts compare Llama 3.3 70B PEFT against Llama 3.3 70B Base and Llama 3.1 8B PEFT.",
    "Each main contrast first averages the matched alternative-minus-reference differences equally within each diagnosis.",
    "Each diagnosis then has equal weight. Other factors are held fixed within each configuration pair.",
    "In the Llama 3.3 70B PEFT vs Llama 3.1 8B Base comparison both LLM and tuning status change jointly.",
    "The LLM-by-PEFT interaction is (70B PEFT - 70B Base) - (8B PEFT - 8B Base), averaged equally across the same 18 embedding x retrieval contexts.",
    "The interaction is calculated within each shared bootstrap replicate and is included in the main Holm family. Configuration accuracies and the number of configuration pairs are omitted for the four-configuration interaction.",
    "Differences are expressed in percentage points. A positive interaction indicates a larger PEFT effect at 70B than at 8B.",
    paste("Nonparametric paired bootstrap:", iterations, "replicates; RNG seed", seed),
    "Each replicate samples complete case IDs with replacement using one shared set of weights across all configurations and both outcomes.",
    "Intervals are pointwise 95% bootstrap percentile intervals for differences; configuration intervals use Clopper-Pearson.",
    "Two-sided centered bootstrap p-value: (1 + sum(abs(T* - T) >= abs(T))) / (B + 1), testing a zero difference.",
    "Reference for null centering: Hesterberg, What Teachers Should Know About the Bootstrap, section 4.7 (doi:10.1080/00031305.2015.1089789).",
    sprintf("Smallest reportable raw bootstrap p-value: %.6g. A tail count of zero indicates the simulation resolution.", 1 / (iterations + 1)),
    paste("Holm for the main results: one family of", nrow(paired$main) / length(OUTCOMES), "tests per task and endpoint."),
    paste("Exploratory context results: Holm separately by factor family, task and endpoint.",
          paste(paste(names(counts), counts, sep = "="), collapse = ", ")),
    "Context-specific estimates are descriptive of those combinations; differences across contexts are not formal interaction tests.",
    "Resampling assumes independent diagnoses. Uncertainty concerns the evaluated cases and fixed configurations, and excludes variation between training runs.",
    "",
    "01_observed/configuration_accuracy.csv: 72 observed accuracies and binomial intervals per endpoint.",
    "02_paired/paired_main_contrasts.csv: equal-weight contrasts, 95% intervals and raw/Holm bootstrap p-values.",
    "02_paired/paired_context_contrasts.csv: matched cells, case transitions, 95% intervals and raw/Holm bootstrap p-values.",
    "03_figures/01_paired_forest.png: main contrasts and intervals on a shared pp scale across endpoints.",
    "03_figures/02_accuracy_heatmap.png: compact overview of all four factors and both endpoints.",
    "03_figures/03_accuracy_profiles.png: readable Base/PEFT profiles with configuration-level intervals.",
    "03_figures/04_context_heatmap_exact.png and 05_context_heatmap_partial.png: context-specific one-factor comparisons.",
    "03_figures/06_llm_configurations_vs_8b_base.png: context-specific differences for LLM configurations vs 8B Base.",
    "03_figures/figures.pdf: all six figures as vector pages.",
    "The joint manuscript forest is saved in the sibling directory main_analysis_manuscript (SVG and 600 dpi TIFF).",
    "",
    capture.output(sessionInfo())
  ), file.path(output_dir, "analysis_notes.txt"))
}

main <- function(args) {
  usage <- "Usage: Rscript main_analysis_paired.R [project_dir] [bootstrap_replicates]"
  if (length(args) == 1L && args[1] %in% c("-h", "--help")) {
    cat(usage, "\n", "Defaults: script directory and ", DEFAULT_BOOTSTRAP_REPLICATES, " replicates.\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) > 2L) stop(usage)
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  project_dir <- if (length(args) >= 1L) args[1L] else if (!is.na(script)) dirname(script) else "."
  project_dir <- normalizePath(project_dir, winslash = "/", mustWork = TRUE)
  iteration_arg <- if (length(args) >= 2L) args[2L] else as.character(DEFAULT_BOOTSTRAP_REPLICATES)
  iterations <- suppressWarnings(as.integer(iteration_arg))
  if (!grepl("^[0-9]+$", iteration_arg) || is.na(iterations) || iterations < 100L) {
    stop("bootstrap_replicates must be a whole number of at least 100.")
  }
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("The manuscript figure requires ggplot2. Install it with install.packages('ggplot2').")
  }
  if (!all(capabilities(c("cairo", "tiff")))) stop("The manuscript exports require Cairo and TIFF support.")
  seeds <- c(ICD10 = 20261125L, ICDO = 20261126L)
  main_results <- setNames(vector("list", length(TASKS)), names(TASKS))
  for (task in names(TASKS)) {
    input_dir <- file.path(project_dir, paste0("glmm_", tolower(task)))
    output_dir <- paste0(input_dir, "_paired_results")
    input <- read_inputs(input_dir, task)
    scores <- condition_scores(input, task)
    contrasts <- contrast_design(input$design)
    message(TASKS[[task]], ": ", nrow(input$scores[[1L]]), " paired cases, ", nrow(input$design),
            " configurations, ", iterations, " bootstrap replicates.")
    draws <- bootstrap_cell_counts(input$scores, iterations, seeds[[task]])
    paired <- paired_results(input, contrasts, draws)
    main_results[[task]] <- paired$main
    write_analysis(input, scores, paired, output_dir, task, iterations, seeds[[task]])
    message("Results: ", normalizePath(output_dir))
  }
  manuscript_dir <- file.path(project_dir, "main_analysis_manuscript")
  save_manuscript_forest(main_results, manuscript_dir)
  message("Manuscript figure: ", normalizePath(manuscript_dir))
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly = TRUE))
