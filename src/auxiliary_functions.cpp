#include "RcppArmadillo.h"

//[[Rcpp::depends(RcppArmadillo)]]

arma::mat matrix_sign(const arma::mat & M) {
    arma::mat S = M;
    
    for (auto & val : S) {
        if (val > 0) {
            val = 1.0;
        }
        else if (val < 0) {
            val = -1.0;
        }
        else {
            val = 0.0;
        }
    }
    
    return S;
}

arma::mat matrix_nonzero(const arma::mat & M) {
    arma::mat S = M;
    
    for (auto & val : S) {
        if (val < 0) {
            val = 0.0;
        }
    }
    
    return S;
}

bool matrix_condition(const arma::mat & M, const double & x) {
    bool s = false;
    for (auto & val : M) {
        if (x > val) {
            s = true;
            break;
        }
    }
    
    return s;
}

double max_window(const arma::mat & x, const int & w, const int & i) {
    const int l = std::max(i - w, 0);
    const int u = std::max(i - 1, 0);
    
    double max = x[l];
    for (int j = l; j <= u; j++) {
        if (x[j] > max) {
            max = x[j];
        }
    }
    
    return max;
}


////
//[[Rcpp::export]]
arma::colvec loocv(const arma::mat & O, const arma::colvec & y, const arma::colvec & b, const double & lambda) {
    //
    const int & p = O.n_cols;
    
    //
    const arma::mat & OT = arma::trans(O);
    
    //
    arma::mat OiOT;
    if (lambda < 1e-8) {
        OiOT = arma::pinv(O); 
    }
    else {
        const arma::mat & Ip = lambda * arma::eye(p, p);
        const arma::mat & OTO = OT * O;
        OiOT = arma::solve(OTO + Ip, OT, arma::solve_opts::likely_sympd);
    }
    
    //
    const arma::colvec & h = arma::trans(arma::sum(OT % OiOT, 0));
    if (h.max() > 1.0 - 1e-8) {
        Rcpp::stop("The leave-one-out cross-validation is undefined, as the output layer interpolates at least one observation; set 'lambda' larger than 0, or use 'folds'.");
    }
    
    const arma::colvec & r = y - O * b;
    const arma::colvec & e = r / (1.0 - h);
    
    const arma::colvec yhat = y - e;
    return yhat;
}


////
//[[Rcpp::export]]
arma::mat importance_score(const arma::mat &X, const arma::mat &W) {
    const int & N = W.n_rows;
    
    arma::mat Z = arma::abs(W);
    if (N > 0) {
        const arma::rowvec & X_abs = arma::sum(arma::abs(X.head_cols(N)), 0);
        Z.each_col() %= arma::trans(X_abs);
    }
    
    return Z;
}

////
//[[Rcpp::export]]
std::vector<std::string> classify_cpp(const arma::mat &y, const std::vector<std::string> &C, const double &t, const double &b) {
    const int & N = y.n_rows;
    const int & d = y.n_cols;
    
    std::vector<std::string> yc(N);
    for (int n = 0; n < N; n++) {
        //
        const arma::rowvec & y_n = y.row(n);
        
        // Index of the largest (i) and second largest (j) prediction
        int i = 0; 
        int j = 1; 
        if (y_n[1] > y_n[0]) {
            i = 1; 
            j = 0;
        }
        
        // Number of predictions exceeding the threshold
        int s = 0; 
        if (y_n[0] > t) {
            s += 1;
        }
        
        if (y_n[1] > t) {
            s += 1;
        }
        
        //
        for (int k = 2; k < d; k++) {
            //
            if (y_n[k] > t) {
                s += 1;
            }
            
            //
            if (y_n[k] > y_n[i]) {
                j = i; 
                i = k; 
            }
            else if (y_n[k] > y_n[j]) {
                j = k;
            }
        }
        
        // Margin between largest and second largest prediction
        const double m = y_n[i] - y_n[j];
        
        // 
        if (s < 1) {
            yc[n] = "NO VALUE ABOVE THRESHOLD";
        }
        else if (m < b) {
            yc[n] = "MARGIN SMALLER THAN BUFFER";
        }
        else {
            yc[n] = C[i];
        }
    }
    
    return yc;
}