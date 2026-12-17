#include "RcppArmadillo.h"

//[[Rcpp::depends(RcppArmadillo)]]

arma::mat sigmoid(arma::mat x) {
    x = 1.0 / (1.0 + arma::exp(-x));
    return x;
}

arma::mat tanh(arma::mat x) {
    x = arma::tanh(x);
    return x;
}

arma::mat relu(arma::mat x) {
    x.transform([](double v) { return v < 0.0 ? 0.0 : v; });
    return x;
}

arma::mat sin(arma::mat x) {
    x = arma::sin(x);
    return x;
}

arma::mat silu(arma::mat x) {
    x = x / (1.0 + arma::exp(-x));
    return x;
}

arma::mat softplus(arma::mat x) {
    x.transform([](double v) { return std::max(v, 0.0) + std::log1p(std::exp(-std::abs(v))); });
    return x;
}

arma::mat softsign(arma::mat x) {
    x = x / (1.0 + arma::abs(x));
    return x;
}

arma::mat sqnl(arma::mat x) {
    x.transform([](double v) {
        if (v < -2.0) {
            return -1.0;
        }
        else if (v < 0.0) {
            return v + 0.25 * v * v;
        }
        else if (v < 2.0) {
            return v - 0.25 * v * v;
        }
        else {
            return 1.0;
        }
    });

    return x;
}

arma::mat gaussian(arma::mat x) {
    x = arma::exp(-arma::square(x));
    return x;
}

arma::mat sqrbf(arma::mat x) {
    x.transform([](double v) {
        const double a = std::abs(v);
        if (a <= 1.0) {
            return 1.0 - 0.5 * a * a;
        }
        else if (a < 2.0) {
            return 0.5 * (2.0 - a) * (2.0 - a);
        }
        else {
            return 0.0;
        }
    });

    return x;
}

arma::mat bentidentity(arma::mat x) {
    x = 0.5 * (arma::sqrt(arma::square(x) + 1.0) - 1.0) + x;
    return x;
}

arma::mat identity(arma::mat x) {
    return x;
}
