#include "RcppArmadillo.h"

//[[Rcpp::depends(RcppArmadillo)]]

#include "auxiliary_functions.hpp"
#include "activation_functions.hpp"

typedef arma::mat (*FnPtr)(arma::mat);

const std::map<std::string, FnPtr> activation_map = {
    {"sigmoid", sigmoid},
    {"tanh", tanh},
    {"sin", sin},
    {"relu", relu},
    {"silu", silu},
    {"softplus", softplus},
    {"softsign", softsign},
    {"sqnl", sqnl},
    {"gaussian", gaussian},
    {"sqrbf", sqrbf},
    {"bentidentity", bentidentity},
    {"identity", identity}
};

//[[Rcpp::export]]
std::vector<arma::mat> rwnn_forward(const arma::mat & X,
                                    const std::vector<arma::mat> & W,
                                    const std::vector<std::string> & activation,
                                    const std::vector<bool> & bias) {
    const unsigned int & M = W.size();

    std::vector<arma::mat> H(M);
    for (unsigned int m = 0; m < M; m++) {
        const auto & f_m = activation_map.find(activation[m]);
        if (f_m == activation_map.end()) {
            Rcpp::stop("Unknown activation function: '" + activation[m] + "'.");
        }

        const arma::mat & H_m = (m == 0) ? X : H[m - 1];

        arma::mat Z_m;
        if (bias[m]) {
            Z_m = H_m * W[m].tail_rows(W[m].n_rows - 1);
            Z_m.each_row() += W[m].row(0);
        }
        else {
            Z_m = H_m * W[m];
        }

        H[m] = f_m->second(std::move(Z_m));
    }

    return H;
}
