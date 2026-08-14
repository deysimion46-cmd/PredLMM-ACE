# Code to generate family and unrelated person...

sim_family <- function(p, n_fam = 10, n_unrelated = 100) {
  
  M <- length(p)
  
  # Father's genotype
  d <- matrix(0, nrow = n_fam, ncol = M)
  for (j in 1:M) {
    d[, j] <- rbinom(n_fam, 2, p[j])
  }
  
  # Mother's genotype
  m <- matrix(0, nrow = n_fam, ncol = M)
  for (j in 1:M) {
    m[, j] <- rbinom(n_fam, 2, p[j])
  }
  
  # Two siblings per family
  s <- matrix(0, nrow = 2 * n_fam, ncol = M)
  
  for (i in 1:n_fam) {
    for (j in 1:M) {
      
      father_alleles <- if (d[i, j] == 2) {
        c(1, 1)
      } else if (d[i, j] == 1) {
        c(sample(c(0, 1), 1), sample(c(0, 1), 1))
      } else {
        c(0, 0)
      }
      
      mother_alleles <- if (m[i, j] == 2) {
        c(1, 1)
      } else if (m[i, j] == 1) {
        c(sample(c(0, 1), 1), sample(c(0, 1), 1))
      } else {
        c(0, 0)
      }
      
      s[2 * i - 1, j] <- father_alleles[1] + mother_alleles[1]
      s[2 * i, j]     <- father_alleles[2] + mother_alleles[2]
    }
  }
  
  # Unrelated individuals
  u <- matrix(0, nrow = n_unrelated, ncol = M)
  for (j in 1:M) {
    u[, j] <- rbinom(n_unrelated, 2, p[j])
  }
  
  w <- rbind(s, u)
  N <- nrow(w)
  
  # PED file: family ID, individual ID, paternal ID, maternal ID, sex, phenotype, alleles
  x <- matrix(0, nrow = N, ncol = 6 + 2 * M)
  
  for (i in 1:n_fam) {
    x[2 * i - 1, 1] <- i
    x[2 * i, 1]     <- i
  }
  
  x[(2 * n_fam + 1):N, 1] <- (n_fam + 1):(n_fam + n_unrelated)
  x[, 2] <- 1:N
  
  for (i in 1:N) {
    for (j in 1:M) {
      if (w[i, j] == 0) {
        x[i, 6 + 2 * j - 1] <- 1
        x[i, 6 + 2 * j]     <- 1
      } else if (w[i, j] == 1) {
        x[i, 6 + 2 * j - 1] <- 1
        x[i, 6 + 2 * j]     <- 2
      } else {
        x[i, 6 + 2 * j - 1] <- 2
        x[i, 6 + 2 * j]     <- 2
      }
    }
  }
  
  write.table(x, "sim.ped", row.names = FALSE, col.names = FALSE, quote = FALSE)
  
  # MAP file
  y <- matrix(0, nrow = M, ncol = 4)
  y[, 1] <- 1
  y[, 2] <- 1:M
  y[, 4] <- 1:M
  
  write.table(y, "sim.map", row.names = FALSE, col.names = FALSE, quote = FALSE)
  
  return(list(genotype = w, ped = x, map = y))
}


