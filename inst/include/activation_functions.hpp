#ifndef activation_functions
#define activation_functions

#include <RcppArmadillo.h>

arma::mat sigmoid(arma::mat x);

arma::mat tanh(arma::mat x);

arma::mat sin(arma::mat x);

arma::mat relu(arma::mat x);

arma::mat silu(arma::mat x);

arma::mat softplus(arma::mat x);

arma::mat softsign(arma::mat x);

arma::mat sqnl(arma::mat x);

arma::mat gaussian(arma::mat x);

arma::mat sqrbf(arma::mat x);

arma::mat bentidentity(arma::mat x);

arma::mat identity(arma::mat x);

#endif //activation_functions
