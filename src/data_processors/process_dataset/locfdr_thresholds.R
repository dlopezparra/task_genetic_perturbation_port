# Genetic interaction thresholds as in double_perturbation_analysis.Rmd (Ahlmann-Eltze et al. 2025):
# set.seed(1); locfdr(error, nulltype = 1); thresholds = the positive / negative deviation whose
# local fdr is closest to 0.05.
# usage: Rscript locfdr_thresholds.R <errors.txt> <out.txt>
args <- commandArgs(trailingOnly = TRUE)
error <- scan(args[1], quiet = TRUE)
set.seed(1)
est <- locfdr::locfdr(error, nulltype = 1, plot = 0)
pos <- which(error > 0)
neg <- which(error < 0)
upper <- error[pos][which.min(abs(est$fdr[pos] - 0.05))]
lower <- error[neg][which.min(abs(est$fdr[neg] - 0.05))]
cat(sprintf("locfdr null (mlest): delta %.4f sigma %.4f p0 %.4f\n",
            est$fp0["mlest", "delta"], est$fp0["mlest", "sigma"], est$fp0["mlest", "p0"]))
writeLines(format(c(lower, upper), digits = 17), args[2])
