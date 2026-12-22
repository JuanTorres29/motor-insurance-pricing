# The same tariff, written again in R from the two original tables.
#
#   Rscript r/check.R
#
# It shares no code with pricing.py. It reads the public tables, cleans them, fits the models
# and compares every factor and every interval with tariff.csv. It stops if one is off by more
# than 0.001, which is the rounding of the file.

library(nanoparquet) # reads the tables
library(sandwich)    # intervals from the real residuals

CAP <- 20000 # euros per claim; the excess is shared by everyone

# ---- data -------------------------------------------------------------------

root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
dir.create(file.path(root, "data"), showWarnings = FALSE)

read_public <- function(name, id) {
  file <- file.path(root, "data", paste0(name, ".parquet"))
  url <- sprintf("https://data.openml.org/datasets/0004/%d/dataset_%d.pq", id, id)
  if (!file.exists(file)) download.file(url, file, mode = "wb", quiet = TRUE)
  table <- as.data.frame(read_parquet(file))
  table[order(table$IDpol), ]
}

policies <- read_public("policies", 41214)
claims <- read_public("claims", 41215)

# Every policy before the first one without a claim has a claim: that block can't set a price.
start <- policies$IDpol[policies$ClaimNb == 0][1]
kept <- policies[policies$IDpol >= start, ]
paid <- claims[claims$IDpol %in% kept$IDpol, ]

per_policy <- function(value) {
  total <- numeric(nrow(kept))
  sums <- tapply(value, match(paid$IDpol, kept$IDpol), sum)
  total[as.integer(names(sums))] <- sums
  total
}
kept$claims <- per_policy(rep(1, nrow(paid)))
kept$paid <- per_policy(paid$ClaimAmount)
kept$capped <- per_policy(pmin(paid$ClaimAmount, CAP))
kept$years <- pmin(kept$Exposure, 1)

in_block <- claims$IDpol < start
orphan <- !claims$IDpol %in% policies$IDpol
stopifnot(
  sum(kept$claims) + sum(in_block) + sum(orphan) == nrow(claims),
  abs(sum(kept$paid) + sum(claims$ClaimAmount[in_block | orphan]) - sum(claims$ClaimAmount)) < 0.01
)

# ---- levels -----------------------------------------------------------------

bands <- function(x, last, labels, reference) relevel(cut(x, c(-Inf, last, Inf), labels), reference)

kept <- within(kept, {
  age <- bands(DrivAge, c(19, 21, 24, 29, 39, 49, 59, 69),
    c("18 to 19", "20 to 21", "22 to 24", "25 to 29", "30 to 39", "40 to 49", "50 to 59", "60 to 69", "70 or more"), "40 to 49")
  car <- bands(VehAge, c(2, 5, 10, 15, 20), c("0 to 2 years", "3 to 5", "6 to 10", "11 to 15", "16 to 20", "21 or more"), "0 to 2 years")
  power <- bands(VehPower, c(4, 5, 6, 7, 9, 11), c("4", "5", "6", "7", "8 to 9", "10 to 11", "12 or more"), "6")
  area <- relevel(factor(Area, LETTERS[1:6], c("A, countryside", "B", "C", "D", "E", "F, city centre")), "C")
  fuel <- factor(VehGas, c("Regular", "Diesel"), c("Petrol", "Diesel"))
  brand <- factor(VehBrand, paste0("B", c(1:6, 10:14)))
  region <- factor(Region)
})

# ---- models -----------------------------------------------------------------

# Bühlmann-Straub: the fewer claims a region has, the closer it stays to the average.
credibility <- function(observed, expected, dispersion) {
  ratio <- observed / expected
  m <- sum(expected)
  between <- (sum(expected * (ratio - 1)^2) - (length(ratio) - 1) * dispersion) / (m - sum(expected^2) / m)
  z <- expected / (expected + dispersion / between)
  data.frame(times = 1 + z * (ratio - 1), se = sqrt(z * dispersion / expected) / (1 + z * (ratio - 1)))
}

severity <- glm(capped / claims ~ age + car, Gamma("log"), kept, weights = claims, subset = claims > 0)

tariff <- function(exposure) {
  kept$exposure <- exposure
  effect <- setNames(rep(0, nlevels(kept$region)), levels(kept$region))
  start <- NULL
  for (step in 1:6) { # factors given the regions, then regions given the factors
    kept$offset <- log(exposure) + effect[as.character(kept$region)]
    frequency <- glm(claims ~ age + car + area + power + fuel + brand, poisson, kept, offset = offset, start = start, control = list(epsilon = 1e-12))
    start <- coef(frequency)
    mu <- fitted(frequency)
    expected <- tapply(mu / exp(effect[as.character(kept$region)]), kept$region, sum)
    regions <- credibility(tapply(kept$claims, kept$region, sum), expected, sum((kept$claims - mu)^2) / sum(mu))
    effect[] <- log(regions$times)
  }
  list(frequency = frequency, regions = regions, effect = effect)
}

main <- tariff(kept$years)
on_top <- tariff(kept$years * kept$BonusMalus / 100) # when the law applies the bonus afterwards

# The price is a product, so logs add up and so do their variances.
add <- function(a, b) { b <- b[names(a)]; b[is.na(b)] <- 0; setNames(a + b, names(a)) }
log_times <- add(coef(main$frequency), coef(severity))[-1]
se <- sqrt(add(diag(sandwich(main$frequency)), diag(vcov(severity))))[-1]
log_on_top <- add(coef(on_top$frequency), coef(severity))[-1]

mine <- rbind(
  data.frame(key = names(log_times), times = exp(log_times), low = exp(log_times - 1.96 * se), high = exp(log_times + 1.96 * se), on_top = exp(log_on_top)),
  with(main$regions, data.frame(key = levels(kept$region), times, low = times * exp(-1.96 * se), high = times * exp(1.96 * se), on_top = on_top$regions$times))
)

# ---- comparison -------------------------------------------------------------

published <- read.csv(file.path(root, "tariff.csv"), encoding = "UTF-8")
short <- c("Driver's age" = "age", "Car's age" = "car", Area = "area", "Power class" = "power", Fuel = "fuel", "Brand group" = "brand", Region = "")
names_of_regions <- c(
  R11 = "Île-de-France", R21 = "Champagne-Ardenne", R22 = "Picardie", R23 = "Haute-Normandie", R24 = "Centre", R25 = "Basse-Normandie", R26 = "Bourgogne", R31 = "Nord-Pas-de-Calais",
  R41 = "Lorraine", R42 = "Alsace", R43 = "Franche-Comté", R52 = "Pays de la Loire", R53 = "Bretagne", R54 = "Poitou-Charentes", R72 = "Aquitaine", R73 = "Midi-Pyrénées", R74 = "Limousin",
  R82 = "Rhône-Alpes", R83 = "Auvergne", R91 = "Languedoc-Roussillon", R93 = "Provence-Alpes-Côte d'Azur", R94 = "Corse"
)
published$key <- paste0(short[published$factor], published$level)
is_region <- mine$key %in% names(names_of_regions)
mine$key[is_region] <- names_of_regions[mine$key[is_region]]
published <- published[published$low_95 != published$high_95, ] # the reference levels are 1 by definition

both <- merge(published, mine, by = "key")
stopifnot(nrow(both) == nrow(published), nrow(both) == nrow(mine))
gap <- abs(as.matrix(both[c("times.x", "low_95", "high_95", "times_if_bonus_is_applied_on_top")]) - as.matrix(both[c("times.y", "low", "high", "on_top")]))

balance <- sum(kept$paid) / sum(exp(log(kept$years) + main$effect[as.character(kept$region)] + model.matrix(main$frequency) %*% coef(main$frequency) + model.matrix(~ age + car, kept) %*% coef(severity)))
base <- balance * exp(coef(main$frequency)[1] + coef(severity)[1])

cat(sprintf("%s policies, %s claims, %s euros\n", format(nrow(kept), big.mark = ","), format(sum(kept$claims), big.mark = ","), format(round(sum(kept$paid)), big.mark = ",")))
cat(sprintf("reference driver: %.2f euros a year\n", base))
cat(sprintf("%d levels, %d figures compared with tariff.csv; largest difference %.4f\n", nrow(both), length(gap), max(gap)))
stopifnot(max(gap) <= 0.001)
cat("R and Python give the same tariff\n")
