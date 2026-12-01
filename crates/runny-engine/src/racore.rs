//! Native Rust `racore/The1` Engine Integration for RUNNY:
//! 1. Racore Runtime Acceleration (`RacoreConfig`):
//!    - Padé minimax rational activations (`pade_tanh`, `pade_exp`)
//!    - Sparse FFN block gating (`ffn_prune_rel`) so dormant 32-weight Q4 blocks are skipped
//!    - Adaptive confidence-gated layer early-exit (`early_exit_threshold` after `min_exit_fraction`)
//! 2. `The1` Inductive Symbolic World Model (`the1_discover`):
//!    - Pure-Rust few-shot symbolic equation discovery with rational constant snapping
//!      and Occam complexity scoring (mirrors `racore/The1`).

use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct RacoreConfig {
    pub enabled: bool,
    /// Relative activation magnitude threshold below which `ffn_mid` values are pruned (`0.0` = off).
    pub ffn_prune_rel: f32,
    /// Relative residual norm delta threshold for adaptive layer early-exit (`0.0` = off).
    pub early_exit_threshold: f32,
    /// Minimum fraction of layers executed before adaptive early-exit can trigger (`0.0..=1.0`).
    pub min_exit_fraction: f32,
}

impl RacoreConfig {
    pub const fn off() -> Self {
        Self {
            enabled: false,
            ffn_prune_rel: 0.0,
            early_exit_threshold: 0.0,
            min_exit_fraction: 1.0,
        }
    }

    /// Balanced Racore runtime acceleration: skips dormant FFN blocks and upper converged layers
    /// without degrading output coherence.
    pub const fn balanced() -> Self {
        Self {
            enabled: true,
            ffn_prune_rel: 0.05,
            early_exit_threshold: 0.14,
            min_exit_fraction: 0.85,
        }
    }
}

#[derive(Clone, Debug)]
pub struct The1Result {
    pub equation: String,
    pub latex: String,
    pub train_r2: f64,
    pub rmse: f64,
    pub complexity: usize,
    pub elapsed_ms: f64,
}

fn snap_rational(val: f64, tol: f64) -> f64 {
    if val.abs() < tol {
        return 0.0;
    }
    let rounded = val.round();
    if (val - rounded).abs() <= tol {
        return rounded;
    }
    let mut best = val;
    let mut best_err = tol;
    for den in 2..=12 {
        let num = (val * den as f64).round();
        let cand = num / den as f64;
        let err = (val - cand).abs();
        if err < best_err {
            best_err = err;
            best = cand;
        }
    }
    best
}

fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut pivot = i;
        let mut max_v = a[i][i].abs();
        for r in (i + 1)..n {
            if a[r][i].abs() > max_v {
                max_v = a[r][i].abs();
                pivot = r;
            }
        }
        if max_v < 1e-12 {
            return None;
        }
        if pivot != i {
            a.swap(i, pivot);
            b.swap(i, pivot);
        }
        let diag = a[i][i];
        for c in i..n {
            a[i][c] /= diag;
        }
        b[i] /= diag;
        for r in 0..n {
            if r == i {
                continue;
            }
            let factor = a[r][i];
            if factor.abs() < 1e-15 {
                continue;
            }
            for c in i..n {
                a[r][c] -= factor * a[i][c];
            }
            b[r] -= factor * b[i];
        }
    }
    Some(b)
}

fn fit_ols(cols: &[&[f64]], y: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
    let k = cols.len();
    let n = y.len();
    if k == 0 || n == 0 {
        return None;
    }
    let mut xtx = vec![vec![0.0f64; k]; k];
    let mut xty = vec![0.0f64; k];
    for i in 0..k {
        xtx[i][i] += 1e-9; // tiny ridge guard
        for r in 0..n {
            xty[i] += cols[i][r] * y[r];
        }
        for j in i..k {
            let mut s = 0.0;
            for r in 0..n {
                s += cols[i][r] * cols[j][r];
            }
            xtx[i][j] += s;
            if i != j {
                xtx[j][i] += s;
            }
        }
    }
    let coeffs = solve_linear(xtx, xty)?;
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for r in 0..n {
        let mut pred = 0.0;
        for i in 0..k {
            pred += coeffs[i] * cols[i][r];
        }
        let err = y[r] - pred;
        ss_res += err * err;
        let dt = y[r] - y_mean;
        ss_tot += dt * dt;
    }
    let r2 = if ss_tot > 1e-12 {
        1.0 - ss_res / ss_tot
    } else if ss_res < 1e-12 {
        1.0
    } else {
        0.0
    };
    let rmse = (ss_res / n as f64).sqrt();
    Some((coeffs, r2, rmse))
}

struct BasisTerm {
    name: String,
    latex: String,
    complexity: usize,
    vals: Vec<f64>,
}

fn build_basis(x_rows: &[Vec<f64>], var_names: &[String]) -> Vec<BasisTerm> {
    let n = x_rows.len();
    let d = x_rows.first().map(|r| r.len()).unwrap_or(0);
    let mut terms = Vec::new();
    let vname = |i: usize| -> String {
        var_names
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("x{}", i + 1))
    };

    terms.push(BasisTerm {
        name: "1".to_string(),
        latex: "1".to_string(),
        complexity: 1,
        vals: vec![1.0; n],
    });

    for i in 0..d {
        let name = vname(i);
        let col: Vec<f64> = x_rows.iter().map(|r| r[i]).collect();
        terms.push(BasisTerm {
            name: name.clone(),
            latex: name.clone(),
            complexity: 1,
            vals: col.clone(),
        });
        terms.push(BasisTerm {
            name: format!("{name}^2"),
            latex: format!("{name}^2"),
            complexity: 2,
            vals: col.iter().map(|&v| v * v).collect(),
        });
        if col.iter().all(|&v| v >= 0.0) {
            terms.push(BasisTerm {
                name: format!("sqrt({name})"),
                latex: format!("\\sqrt{{{name}}}"),
                complexity: 2,
                vals: col.iter().map(|&v| v.sqrt()).collect(),
            });
        }
        if col.iter().all(|&v| v.abs() > 1e-9) {
            terms.push(BasisTerm {
                name: format!("1/{name}"),
                latex: format!("\\frac{{1}}{{{name}}}"),
                complexity: 2,
                vals: col.iter().map(|&v| 1.0 / v).collect(),
            });
        }
        terms.push(BasisTerm {
            name: format!("sin({name})"),
            latex: format!("\\sin({name})"),
            complexity: 2,
            vals: col.iter().map(|&v| v.sin()).collect(),
        });
        terms.push(BasisTerm {
            name: format!("cos({name})"),
            latex: format!("\\cos({name})"),
            complexity: 2,
            vals: col.iter().map(|&v| v.cos()).collect(),
        });
    }

    // Pairwise products and higher monomials (e.g. m * v^2 for kinetic energy)
    for i in 0..d {
        for j in (i + 1)..d {
            let ni = vname(i);
            let nj = vname(j);
            terms.push(BasisTerm {
                name: format!("{ni}*{nj}"),
                latex: format!("{ni} {nj}"),
                complexity: 2,
                vals: x_rows.iter().map(|r| r[i] * r[j]).collect(),
            });
            terms.push(BasisTerm {
                name: format!("{ni}*{nj}^2"),
                latex: format!("{ni} {nj}^2"),
                complexity: 3,
                vals: x_rows.iter().map(|r| r[i] * r[j] * r[j]).collect(),
            });
            terms.push(BasisTerm {
                name: format!("{ni}^2*{nj}"),
                latex: format!("{ni}^2 {nj}"),
                complexity: 3,
                vals: x_rows.iter().map(|r| r[i] * r[i] * r[j]).collect(),
            });
        }
    }

    terms
}

fn format_coeff(c: f64, term: &str, latex_term: &str) -> (String, String) {
    if term == "1" {
        let s = if (c - c.round()).abs() < 1e-9 {
            format!("{}", c.round() as i64)
        } else {
            format!("{c:.4}")
        };
        return (s.clone(), s);
    }
    if (c - 1.0).abs() < 1e-9 {
        return (term.to_string(), latex_term.to_string());
    }
    if (c + 1.0).abs() < 1e-9 {
        return (format!("-{term}"), format!("-{latex_term}"));
    }
    let cs = if (c - c.round()).abs() < 1e-9 {
        format!("{}", c.round() as i64)
    } else {
        format!("{c:.4}")
    };
    (format!("{cs}*{term}"), format!("{cs} {latex_term}"))
}

/// Discovers a sparse closed-form symbolic equation from extreme few-shot observations (`racore/The1` native port).
pub fn the1_discover(
    x_rows: &[Vec<f64>],
    y: &[f64],
    var_names: &[String],
    target_name: &str,
    snap_tol: f64,
) -> The1Result {
    let t0 = Instant::now();
    if x_rows.is_empty() || y.len() != x_rows.len() {
        return The1Result {
            equation: format!("{target_name} = 0"),
            latex: format!("{target_name} = 0"),
            train_r2: 0.0,
            rmse: 0.0,
            complexity: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
    }

    let basis = build_basis(x_rows, var_names);
    let mut best_score = f64::INFINITY;
    let mut best_selected: Vec<usize> = Vec::new();
    let mut best_coeffs: Vec<f64> = Vec::new();
    let mut best_r2 = 0.0f64;
    let mut best_rmse = f64::INFINITY;

    let mut chosen: Vec<usize> = Vec::new();
    let max_terms = 4usize.min(y.len());

    // Greedy Occam-regularized sparse subset selection
    for _step in 0..max_terms {
        let mut step_best_idx = None;
        let mut step_best_score = f64::INFINITY;
        let mut step_best_fit: Option<(Vec<f64>, f64, f64)> = None;

        for (idx, term) in basis.iter().enumerate() {
            if chosen.contains(&idx) {
                continue;
            }
            let mut cols: Vec<&[f64]> = chosen.iter().map(|&i| basis[i].vals.as_slice()).collect();
            cols.push(term.vals.as_slice());
            if let Some((coeffs, r2, rmse)) = fit_ols(&cols, y) {
                let comp: usize = chosen.iter().map(|&i| basis[i].complexity).sum::<usize>() + term.complexity;
                let score = rmse + 0.002 * comp as f64;
                if score < step_best_score {
                    step_best_score = score;
                    step_best_idx = Some(idx);
                    step_best_fit = Some((coeffs, r2, rmse));
                }
            }
        }

        let Some(idx) = step_best_idx else { break };
        let (coeffs, r2, rmse) = step_best_fit.unwrap();
        chosen.push(idx);
        if step_best_score < best_score {
            best_score = step_best_score;
            best_selected = chosen.clone();
            best_coeffs = coeffs;
            best_r2 = r2;
            best_rmse = rmse;
        }
        if r2 >= 0.99999 {
            break;
        }
    }

    // Rational constant snapping (`racore/The1` occam snap) + rebuild equation
    let mut snapped_terms = Vec::new();
    let mut snapped_latex = Vec::new();
    let mut total_comp = 0usize;
    let mut active_indices = Vec::new();
    let mut active_coeffs = Vec::new();

    for (&idx, &c) in best_selected.iter().zip(best_coeffs.iter()) {
        let sc = snap_rational(c, snap_tol);
        if sc.abs() < 1e-9 {
            continue;
        }
        active_indices.push(idx);
        active_coeffs.push(sc);
        let (pt, lt) = format_coeff(sc, &basis[idx].name, &basis[idx].latex);
        snapped_terms.push(pt);
        snapped_latex.push(lt);
        total_comp += basis[idx].complexity;
    }

    if !active_indices.is_empty() {
        let n = y.len();
        let y_mean = y.iter().sum::<f64>() / n as f64;
        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;
        for r in 0..n {
            let mut pred = 0.0;
            for (&idx, &c) in active_indices.iter().zip(active_coeffs.iter()) {
                pred += c * basis[idx].vals[r];
            }
            let e = y[r] - pred;
            ss_res += e * e;
            let dt = y[r] - y_mean;
            ss_tot += dt * dt;
        }
        let snapped_r2 = if ss_tot > 1e-12 {
            1.0 - ss_res / ss_tot
        } else {
            1.0
        };
        if snapped_r2 >= best_r2 - 0.005 {
            best_r2 = snapped_r2;
            best_rmse = (ss_res / n as f64).sqrt();
        }
    }

    let eq_rhs = if snapped_terms.is_empty() {
        "0".to_string()
    } else {
        snapped_terms.join(" + ").replace("+ -", "- ")
    };
    let lx_rhs = if snapped_latex.is_empty() {
        "0".to_string()
    } else {
        snapped_latex.join(" + ").replace("+ -", "- ")
    };

    The1Result {
        equation: format!("{target_name} = {eq_rhs}"),
        latex: format!("{target_name} = {lx_rhs}"),
        train_r2: best_r2,
        rmse: best_rmse,
        complexity: total_comp,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_the1_newton_and_kinetic_energy() {
        // F = m * a
        let x = vec![
            vec![1.0, 2.5],
            vec![2.0, 3.0],
            vec![0.5, 4.0],
            vec![3.5, 1.2],
            vec![1.5, 5.0],
            vec![4.0, 2.0],
        ];
        let y: Vec<f64> = x.iter().map(|r| r[0] * r[1]).collect();
        let vars = vec!["m".to_string(), "a".to_string()];
        let res = the1_discover(&x, &y, &vars, "F", 0.04);
        assert!(res.train_r2 > 0.9999, "got r2={} eq={}", res.train_r2, res.equation);

        // E_k = 0.5 * m * v^2
        let yk: Vec<f64> = x.iter().map(|r| 0.5 * r[0] * r[1] * r[1]).collect();
        let vars_k = vec!["m".to_string(), "v".to_string()];
        let res_k = the1_discover(&x, &yk, &vars_k, "E_k", 0.04);
        assert!(res_k.train_r2 > 0.9999, "got r2={} eq={}", res_k.train_r2, res_k.equation);
        assert!(res_k.equation.contains("0.5000*m*v^2"));
    }
}
