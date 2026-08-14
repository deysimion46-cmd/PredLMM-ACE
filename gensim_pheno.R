simulate_family_data <- function(
    M = 16000,
    F = 1000,
    N1 = 2000,
    prop_causal = 0.10,
    sigma_h2 = 0.25,
    sigma_c2 = 0.1,
    sigma_e2 = 0.65,
    out_prefix = "sim",
    seed = 123
) {
  set.seed(seed)
  
  # Allele frequencies
  p <- runif(M, 0.1, 0.5)
  
  N_sib <- 2 * F
  N <- N_sib + N1
  
  G <- matrix(0, nrow = N, ncol = M)
  
  fam_id <- rep(NA, N)
  ind_id <- paste0("ID", seq_len(N))
  father_id <- rep("0", N)
  mother_id <- rep("0", N)
  
  # -----------------------------
  # Generate sibling pairs
  # -----------------------------
  row_id <- 1
  
  for (f in seq_len(F)) {
    
    fid <- paste0("FAM", f)
    
    father <- rbinom(M, 2, p)
    mother <- rbinom(M, 2, p)
    
    sib1 <- integer(M)
    sib2 <- integer(M)
    
    for (j in seq_len(M)) {
      father_alleles <- c(rep(1, father[j]), rep(0, 2 - father[j]))
      mother_alleles <- c(rep(1, mother[j]), rep(0, 2 - mother[j]))
      
      sib1[j] <- sample(father_alleles, 1) + sample(mother_alleles, 1)
      sib2[j] <- sample(father_alleles, 1) + sample(mother_alleles, 1)
    }
    
    G[row_id, ] <- sib1
    G[row_id + 1, ] <- sib2
    
    fam_id[row_id] <- fid
    fam_id[row_id + 1] <- fid
    
    row_id <- row_id + 2
  }
  
  # -----------------------------
  # Generate unrelated individuals
  # -----------------------------
  for (i in row_id:N) {
    G[i, ] <- rbinom(M, 2, p)
    fam_id[i] <- paste0("UNR", i)
  }
  
  # -----------------------------
  # Standardized genotype matrix W
  # -----------------------------
  W <- sweep(G, 2, 2 * p, "-")
  W <- sweep(W, 2, sqrt(2 * p * (1 - p)), "/")
  
  # -----------------------------
  # Causal SNP effects
  # -----------------------------
  m_causal <- floor(prop_causal * M)
  causal_idx <- sample(seq_len(M), m_causal)
  
  gamma <- rep(0, M)
  gamma[causal_idx] <- rnorm(m_causal, mean = 0, sd = sqrt(sigma_h2 / m_causal))
  
  genetic_effect <- as.vector(W %*% gamma)
  
  # -----------------------------
  # Shared family/environmental effect
  # -----------------------------
  C <- rep(0, N)
  
  for (f in seq_len(F)) {
    idx <- which(fam_id == paste0("FAM", f))
    c_f <- rnorm(1, mean = 0, sd = sqrt(sigma_c2))
    C[idx] <- c_f
  }
  
  # -----------------------------
  # Residual and phenotype
  # -----------------------------
  epsilon <- rnorm(N, mean = 0, sd = sqrt(sigma_e2))
  
  Y <- genetic_effect + C + epsilon
  
  # -----------------------------
  # Pedigree/family file
  # -----------------------------
  ped_info <- data.frame(
    FID = fam_id,
    IID = ind_id,
    PID = father_id,
    MID = mother_id,
    SEX = 1,
    PHENO = Y
  )
  
  # -----------------------------
  # PLINK-style PED genotype coding
  # A1/A2 coding: genotype 0 = A A, 1 = A B, 2 = B B
  # -----------------------------
  geno_ped <- do.call(
    cbind,
    lapply(seq_len(M), function(j) {
      a1 <- ifelse(G[, j] == 0, "A",
                   ifelse(G[, j] == 1, "A", "B"))
      a2 <- ifelse(G[, j] == 0, "A",
                   ifelse(G[, j] == 1, "B", "B"))
      cbind(a1, a2)
    })
  )
  
  ped_file <- cbind(ped_info, geno_ped)
  
  # -----------------------------
  # MAP file
  # -----------------------------
  map_file <- data.frame(
    CHR = 1,
    SNP = paste0("rs", seq_len(M)),
    CM = 0,
    BP = seq_len(M)
  )
  
  # -----------------------------
  # Save files
  # -----------------------------
  write.table(
    ped_file,
    file = paste0(out_prefix, ".ped"),
    quote = FALSE,
    row.names = FALSE,
    col.names = FALSE
  )
  
  write.table(
    map_file,
    file = paste0(out_prefix, ".map"),
    quote = FALSE,
    row.names = FALSE,
    col.names = FALSE
  )
  
  write.table(
    ped_info,
    file = paste0(out_prefix, ".faminfo.txt"),
    quote = FALSE,
    row.names = FALSE,
    col.names = TRUE
  )
  
  write.table(
    data.frame(IID = ind_id, PHENO = Y),
    file = paste0(out_prefix, ".phen"),
    quote = FALSE,
    row.names = FALSE,
    col.names = TRUE
  )
  
  save(
    G, W, Y, p, gamma, causal_idx, ped_info,
    file = paste0(out_prefix, ".RData")
  )
  
  return(
    list(
      G = G,
      W = W,
      Y = Y,
      p = p,
      gamma = gamma,
      causal_idx = causal_idx,
      ped_info = ped_info
    )
  )
}



sim <- simulate_family_data(
  M = 16000,
  F = 1000,
  N1 = 2000,
  prop_causal = 0.10,
  sigma_h2 = 0.25,
  sigma_c2 = 0.10,
  sigma_e2 = 0.65,
  out_prefix = "sim_h25_c10",
  seed = 123
)


