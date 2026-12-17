#include "RcppArmadillo.h"

//[[Rcpp::depends(RcppArmadillo)]]

arma::colvec coordinate_descent(const arma::mat & O, const arma::colvec & y,
                                const double & lambda, const arma::colvec & beta0,
                                const int & N, const int & p) {
    const arma::rowvec & o = arma::sum(arma::square(O), 0);
    const arma::rowvec & z = 1.0 + o;

    int i = 0;
    bool converged = false;
    double e_new;
    const double y_ss = arma::dot(y, y);
    arma::colvec beta = beta0;
    arma::colvec residual = y - O * beta;
    while (!converged) {
        e_new = 0.0;
        for (int j = 0; j < p; j++) {
            double beta_j = beta[j];
            double rho_j = arma::dot(O.col(j), residual) + o[j] * beta_j;
            if (rho_j < (-lambda / 2.0)) {
                beta[j] = (rho_j + lambda / 2.0) / z[j];
            }
            else if (rho_j > (lambda / 2.0)) {
                beta[j] = (rho_j - lambda / 2.0) / z[j];
            }
            else {
                beta[j] = 0.0;
            }

            if (beta[j] != beta_j) {
                residual -= (beta[j] - beta_j) * O.col(j);
            }

            if (z[j] * (beta[j] - beta_j) * (beta[j] - beta_j) > e_new) {
                e_new = z[j] * (beta[j] - beta_j) * (beta[j] - beta_j);
            }
        }

        converged = (e_new <= 1e-7 * y_ss) || (i > 1000);
        i++;
    }

    if (e_new > 1e-7 * y_ss) {
        Rcpp::warning("The coordinate descent used to estimate the output weights did not converge; consider increasing 'lambda'.");
    }

    return beta;
}

//[[Rcpp::export]]
Rcpp::List estimate_output_weights(const arma::mat & O, const arma::mat & y, const std::string & lnorm, const double & lambda) {
    const int & N = O.n_rows;
    const int & p = O.n_cols;
    const int & d = y.n_cols;

    arma::mat beta;
    if (lambda < 1e-8) {
        if (p <= N) {
            arma::mat Q, R;
            arma::qr_econ(Q, R, O);

            if (arma::rcond(R) > std::max(N, p) * arma::datum::eps) {
                beta = arma::solve(arma::trimatu(R), arma::trans(Q) * y);
            }
            else {
                beta = arma::pinv(O) * y;
            }
        }
        else {
            beta = arma::pinv(O) * y;
        }
    }
    else if (lnorm == "l2") {
        const arma::mat & OT = arma::trans(O);

        if (p <= N) {
            const arma::mat & Ip = lambda * arma::eye(p, p);
            const arma::mat & OTO = OT * O;
            beta = arma::solve(OTO + Ip, OT * y, arma::solve_opts::likely_sympd);
        }
        else {
            const arma::mat & IN = lambda * arma::eye(N, N);
            const arma::mat & OOT = O * OT;
            beta = OT * arma::solve(OOT + IN, y, arma::solve_opts::likely_sympd);
        }
    }
    else {
        const arma::mat & OT = arma::trans(O);
        const arma::mat & I1 = arma::eye(p, p);
        const arma::mat & OTO = OT * O;
        beta = arma::solve(OTO + I1, OT * y, arma::solve_opts::likely_sympd);
        for (int i = 0; i < d; i++) {
            const arma::colvec & y_i = y.col(i);
            const arma::colvec & beta0_i = beta.col(i);

            arma::colvec beta_i = coordinate_descent(O, y_i, lambda, beta0_i, N, p);
            beta.col(i) = beta_i;
        }
    }

    const arma::mat residual = y - O * beta;
    arma::mat sigma_squared(d, d);
    sigma_squared.fill(arma::datum::nan);
    if (N > p) {
        sigma_squared = arma::trans(residual) * residual / (N - p);
    }

    return Rcpp::List::create(
        Rcpp::Named("beta") = beta,
        Rcpp::Named("sigma") = sigma_squared
    );
}
