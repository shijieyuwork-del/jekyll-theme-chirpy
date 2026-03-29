# ============================================================================
# Data Analytics for Business - Homework 5 Part 2
# Collaborative Filtering
# ============================================================================

# ============================================================================
# Task 1: Manual UBCF Calculation
# ============================================================================

cat("=== Task 1: User-Based Collaborative Filtering (Manual Calculation) ===\n\n")

# --- Rating Matrix ---
ratings <- matrix(c(2, NA, 3,
                     5,  2, NA,
                     4,  4,  1),
                  nrow = 3, byrow = TRUE)
rownames(ratings) <- c("U1", "U2", "U3")
colnames(ratings) <- c("I1", "I2", "I3")

cat("Original Rating Matrix:\n")
print(ratings)
cat("\n")

# --- Step i: Normalize by subtracting user-mean ---
cat("--- Step i: Normalize by subtracting user-mean ---\n\n")

user_means <- rowMeans(ratings, na.rm = TRUE)
cat("User means:\n")
print(user_means)
cat("\n")

# Subtract each user's mean from their ratings
norm <- ratings - user_means  # R recycles the vector column-wise

cat("Normalized Rating Matrix:\n")
print(norm)
cat("\n")

# --- Step ii: Calculate cosine similarities ---
cat("--- Step ii: Calculate cosine similarities ---\n\n")

# Cosine similarity function using only co-rated items (non-NA in both vectors)
cosine_sim <- function(a, b) {
  co_rated <- !is.na(a) & !is.na(b)
  a_co <- a[co_rated]
  b_co <- b[co_rated]
  return(sum(a_co * b_co) / (sqrt(sum(a_co^2)) * sqrt(sum(b_co^2))))
}

# Similarity between U1 and U2
s12 <- cosine_sim(norm["U1", ], norm["U2", ])
cat("Similarity formula: s(U_a, U_b) = sum(r_a * r_b) / (||r_a|| * ||r_b||)\n")
cat("  where r_a, r_b are normalized ratings on co-rated items\n\n")

cat("s12 (U1 vs U2):\n")
cat("  Co-rated items: I1 only\n")
cat("  Numerator: (-0.5)(1.5) = -0.75\n")
cat("  Denominator: sqrt(0.25) * sqrt(2.25) = 0.5 * 1.5 = 0.75\n")
cat(sprintf("  s12 = -0.75 / 0.75 = %.4f\n\n", s12))

# Similarity between U1 and U3
s13 <- cosine_sim(norm["U1", ], norm["U3", ])
cat("s13 (U1 vs U3):\n")
cat("  Co-rated items: I1 and I3\n")
cat("  Numerator: (-0.5)(1.0) + (0.5)(-2.0) = -0.5 + (-1.0) = -1.5\n")
cat(sprintf("  Denominator: sqrt((-0.5)^2 + 0.5^2) * sqrt(1.0^2 + (-2.0)^2) = sqrt(0.5) * sqrt(5.0) = %.4f\n",
    sqrt(0.5) * sqrt(5.0)))
cat(sprintf("  s13 = -1.5 / %.4f = %.4f\n\n", sqrt(0.5) * sqrt(5.0), s13))

# --- Step iii: Predict U1's rating on I2 ---
cat("--- Step iii: Predict U1's rating on I2 ---\n\n")

cat("Prediction formula:\n")
cat("  pred(U1, I2) = mean(U1) + [|s12| * norm(U2,I2) + |s13| * norm(U3,I2)] / [|s12| + |s13|]\n\n")

norm_u2_i2 <- norm["U2", "I2"]  # -1.5
norm_u3_i2 <- norm["U3", "I2"]  #  1.0

cat(sprintf("  Normalized ratings on I2: U2 = %.4f, U3 = %.4f\n", norm_u2_i2, norm_u3_i2))
cat(sprintf("  Weights (absolute similarities): |s12| = %.4f, |s13| = %.4f\n\n", abs(s12), abs(s13)))

pred_norm <- (abs(s12) * norm_u2_i2 + abs(s13) * norm_u3_i2) / (abs(s12) + abs(s13))
pred_raw <- user_means["U1"] + pred_norm

cat(sprintf("  Weighted average (normalized): (%.4f * %.4f + %.4f * %.4f) / (%.4f + %.4f) = %.4f\n",
    abs(s12), norm_u2_i2, abs(s13), norm_u3_i2, abs(s12), abs(s13), pred_norm))
cat(sprintf("  Predicted rating: mean(U1) + pred_norm = %.4f + (%.4f) = %.4f\n\n",
    user_means["U1"], pred_norm, pred_raw))

cat(sprintf("*** Predicted rating of U1 on I2 = %.4f ***\n\n", pred_raw))


# ============================================================================
# Task 2: Collaborative Filtering on MovieLense Data
# ============================================================================

cat("\n=== Task 2: UBCF on MovieLense Data ===\n\n")

# --- Question 2: Load library and data, create personal ratings ---

# Install recommenderlab if not already installed
if (!require("recommenderlab", quietly = TRUE)) {
  install.packages("recommenderlab", repos = "https://cloud.r-project.org")
  library(recommenderlab)
}

# Load MovieLense data
data(MovieLense)
cat(sprintf("MovieLense dataset: %d users x %d movies\n", nrow(MovieLense), ncol(MovieLense)))
cat(sprintf("Total ratings: %d\n\n", length(MovieLense@data@x)))

# The 15 movies to rate (row indices in the MovieLense dataset refer to column indices)
movie_indices <- c(1, 11, 12, 22, 23, 29, 50, 56, 64, 71, 82, 88, 94, 96, 98)
movie_names <- colnames(MovieLense)[movie_indices]

cat("Movies to rate:\n")
for (i in seq_along(movie_indices)) {
  cat(sprintf("  Index %3d: %s\n", movie_indices[i], movie_names[i]))
}
cat("\n")

# Personal ratings for the 15 movies (scale 1-5)
my_ratings <- c(
  5,  # Toy Story (1995)
  4,  # Seven (Se7en) (1995)
  5,  # Usual Suspects, The (1995)
  4,  # Braveheart (1995)
  4,  # Taxi Driver (1976)
  3,  # Batman Forever (1995)
  5,  # Star Wars (1977)
  5,  # Pulp Fiction (1994)
  5,  # Shawshank Redemption, The (1994)
  4,  # Lion King, The (1994)
  4,  # Jurassic Park (1993)
  3,  # Sleepless in Seattle (1993)
  3,  # Home Alone (1990)
  5,  # Terminator 2: Judgment Day (1991)
  5   # Silence of the Lambs, The (1991)
)

# Create a realRatingMatrix for the personal ratings
personal_vector <- rep(NA, ncol(MovieLense))
names(personal_vector) <- colnames(MovieLense)
personal_vector[movie_indices] <- my_ratings

personal_matrix <- as(
  matrix(personal_vector, nrow = 1,
         dimnames = list("MyUser", colnames(MovieLense))),
  "realRatingMatrix"
)

cat("Personal ratings:\n")
for (i in seq_along(movie_indices)) {
  cat(sprintf("  %s: %d\n", movie_names[i], my_ratings[i]))
}
cat("\n")

# --- Question 3: Perform UBCF and predict top 10 ---

# Build UBCF recommender on the MovieLense data
rec_model <- Recommender(MovieLense, method = "UBCF")
cat("Recommender model:\n")
print(rec_model)
cat("\n")

# Predict top 10 recommendations for the personal user
pred <- predict(rec_model, personal_matrix, n = 10)
top10 <- as(pred, "list")[[1]]

cat("*** Top 10 Recommended Movies for Me ***\n")
for (i in seq_along(top10)) {
  cat(sprintf("  %2d. %s\n", i, top10[i]))
}
cat("\n")
