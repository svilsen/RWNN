# Random weight neural networks in R: The RWNN package
The `RWNN`-package implements a variety of random weight neural networks (RWNNs), a simplification of feed-forward neural networks, in `R` using `Rcpp` and `RcppArmadillo`. RWNNs randomly assign the weights of the network between the input-layer and the last hidden-layer, focusing on training the weights between the last hidden-layer and the output-layer. This simplification makes training an RWNN as fast, simple, and efficient as training a (regularised) linear model. However, by randomly drawing the weights between the input and last hidden-layer additional instability is introduced into the network. Therefore, various extensions including deep RWNNs, sparse RWNNs, and ensemble deep RWNNs have been proposed to combat this instability.

The `RWNN` package allows the user to create an RWNN of any depth, letting the user set the number of neurons and activation functions used in each layer, choose how the random weights are sampled, and during estimation of the output-weights it allows for Moore-Penrose inversion, $\ell_1$ regularisation, and $\ell_2$ regularisation. Both regression and classification problems are supported.

-   **Activation functions**: `sigmoid`, `tanh`, `sin`, `relu`, `silu` (default), `softplus`, `softsign`, `sqnl`, `gaussian`, `sqrbf`, `bentidentity`, and `identity`; each hidden-layer can use a different activation function.
-   **Random weights**: Any random number generator with an argument `n` for the number of draws, its other arguments passed through `rng_pars` (default: `runif` on $[-1, 1]$), the quasi-random Halton, Sobol, and torus sequences, or orthogonal weights.
-   **Direct links**: The input can be linked directly to the output-layer (`combine_input = TRUE`), and the output of every hidden-layer can be used when estimating the output-weights (`combine_hidden = TRUE`).

Along with a standard RWNN implementation, a number of popular variations have also been implemented in the `RWNN` package: 

-   **ELM** (extreme learning machine): A simplified version of an RWNN without a link between the input and output layer (this is also the default behaviour of the RWNN implementation).
-   **deep RWNN**: An RWNN with multiple hidden layers, where the output of each hidden-layer is included as features in the model.
-   **sparse RWNN**: Applies sparse auto-encoder ($\ell_1$ regularised) pre-training to reduce the number non-zero weights between the input and the hidden layer (the implementation generalises this concept to allow for both $\ell_1$ and $\ell_2$ regularisation).
-   **ensemble deep RWNN**: An ensemble extension of deep RWNNs using the output of each hidden layer to create an ensemble of RWNNs, each hidden-layer being used to create a separate prediction of the target.

Furthermore, the `RWNN` package also includes general implementations of the following ensemble methods (using RWNNs as base learners):

-   **Stacking**: Stack multiple randomly generated RWNNs, deep RWNNs, or sparse RWNNs and estimate their contribution to a weighted ensemble using either $k$-fold cross-validation, or closed-form leave-one-out cross-validation (`folds = NULL`).
-   **Bagging**: Bootstrap aggregation of RWNNs, deep RWNNs, or sparse RWNNs creates a number of bootstrap samples, sampled with replacement from the training-set. Furthermore, as in random forest, instead of using all features when training each RWNN, a subset of the features are chosen at random.
-   **Boosting**: The boosting implementation is based on stochastic gradient boosting using RWNNs, deep RWNNs, or sparse RWNNs as the base learner. The ensemble is initialised at the mean of the target.

Lastly, in order to improve computational time and memory efficiency, the `RWNN` package includes the following methods for pruning the number of weights and neurons: 

-   **Global magnitude** (weight pruning): Pruning a pre-defined proportion of the weights with lowest magnitude globally across the network.
-   **Uniform magnitude** (weight pruning): Pruning a pre-defined proportion of the weights with lowest magnitude layer-by-layer.
-   **LAMP** (weight pruning): Pruning a pre-defined proportion of the weights with lowest LAMP (layer-adaptive magnitude-based pruning) score globally across the network. The LAMP score is essentially a re-scaled magnitude.
-   **APoZ** (neuron pruning): Pruning a pre-defined proportion of neurons in layers, activated by the ReLU activation function, based on the average proportion of zeros (APoZ).
-   **Correlation** (neuron pruning): Pruning based on the pair-wise correlations between neurons layer-by-layer. A neuron is removed if its correlation exceeds a pre-defined threshold, or if its correlation is not significantly smaller than this pre-defined threshold.
-   **Relief** (weight and neuron pruning): Pruning a pre-defined proportion of the weights that, on average, provide only a small contribution to the next layer. 
-   **Hidden** and **output** (neuron and weight pruning): Removing neurons and weights which are (numerically) zero, e.g., after one of the methods above, or after $\ell_1$ regularisation.
-   **Stack** (ensemble pruning): Removing the RWNNs with (numerically) zero weight from an optimised stack.
-   **User-defined**: Any function taking an RWNN-object and returning a reduced RWNN-object can be passed as the pruning method.

# Installation

The `RWNN`-package depends on `R` (>= 4.1), `Rcpp` (>= 1.0.4.6), `RcppArmadillo` (>= 0.9.500.2.0), `quadprog` (>= 1.5-8), and `randtoolbox` (>= 1.31.0). 

The released version can be installed from CRAN:  
```r
install.packages("RWNN")
```

The development version can be installed from GitHub using the `remotes` package:  
```r
install.packages("remotes")
remotes::install_github("svilsen/RWNN")
```

# Usage
In the following the data is split into training and validation sets. After which a few models are fitted on the training set, reduced, and compared on the validation set.

```r
##
library("RWNN")

## Data set-up
data(example_data)

# Split data into training and validation sets
set.seed(1)
tr <- sample(nrow(example_data), round(0.6 * nrow(example_data)))
example_train <- example_data[tr,]
example_val <- example_data[-tr,]

## Fitting models
n_hidden <- c(10, 15, 5)
lambda <- 0.01

# RWNN
m_rwnn <- rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = lambda)

# sp-RWNN
m_sprwnn <- ae_rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = c(lambda, 0.2), method = "l1")

# Reducing RWNN
m_rwnn_p <- m_rwnn |> 
    reduce_network(method = "correlationtest", rho = 0.9, alpha = 0.05) |> 
    reduce_network(method = "lamp", p = 0.2) |> 
    reduce_network(method = "output")

## Ensemble methods    
# Bagging RWNN
m_bag <- bag_rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = lambda, B = 150)

# Boosting RWNN
m_boost <- boost_rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = lambda, B = 2000, epsilon = 0.005)

# Stacking RWNN
m_stack <- stack_rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = lambda, B = 25, optimise = TRUE)

# Removing RWNNs from stack with weights less than 1e-6 
m_stack_p <- m_stack |> 
    reduce_network(method = "stack", tolerance = 1e-6)

# ed-RWNN
m_ed <- ed_rwnn(y ~ ., data = example_train, n_hidden = n_hidden, lambda = lambda)

## Compare
rmse <- function(m, data_val) {
    return(sqrt(mean((data_val$y - predict(m, newdata = data_val))^2)))
}

data.frame(
    Method = c("RWNN", "sp-RWNN", "Pruning", "Bagging", "Boosting", "Stacking", "L-Stacking", "ed-RWNN"),
    RMSE = sapply(list(m_rwnn, m_sprwnn, m_rwnn_p, m_bag, m_boost, m_stack, m_stack_p, m_ed), rmse, data_val = example_val)
)
#>       Method      RMSE
#> 1       RWNN 0.2394453
#> 2    sp-RWNN 0.3442116
#> 3    Pruning 0.2734863
#> 4    Bagging 0.2758818
#> 5   Boosting 0.3376920
#> 6   Stacking 0.1357602
#> 7 L-Stacking 0.1357602
#> 8    ed-RWNN 0.1328053
```

For classification, the response should be a `factor` (or `type = "classification"` should be set). The predictions are the scores of each class, which can be turned into class labels by setting `class = "classify"`. 
```r
set.seed(1)
tr <- sample(nrow(iris), round(0.6 * nrow(iris)))
iris_train <- iris[tr,]
iris_val <- iris[-tr,]

m_class <- rwnn(Species ~ ., data = iris_train, n_hidden = 50, lambda = 0.01)
p_class <- predict(m_class, newdata = iris_val, class = "classify")

table(Predicted = p_class, Observed = iris_val$Species)
#>             Observed
#> Predicted    setosa versicolor virginica
#>   setosa         18          0         0
#>   versicolor      0         24         0
#>   virginica       0          0        18
```

Hyper-parameters can be optimised by the `caret` package using their generic interface. The following is an example optimising the hyper-parameters of a boosted RWNN. 
```r
library("caret")

lp_boostrwnn <- list(
    type = "Regression",
    library = "RWNN",
    parameters = list(
        parameter = c("n_hidden", "lambda1", "lambda2", "B", "epsilon"),
        class = c("numeric", "numeric", "numeric", "numeric", "numeric"),
        label = c("n_hidden", "lambda1", "lambda2", "B", "epsilon")
    ),
    grid = function(x, y, len = NULL, search = "grid") {
        if (search != "grid") {
            stop("Only 'search = \"grid\"' is implemented.")
        } 
        
        out <- expand.grid(
            n_hidden = 10 * seq_len(len),
            lambda1 = 10^seq(-1, -len), 
            lambda2 = 10^seq(-1, -len),
            B = round(10^seq(0, len - 1)),
            epsilon = 10^seq(-1, -len)
        )
        
        return(out)
    },
    fit = function(x, y, wts, param, lev, last, weights, classProbs, ...) {
        RWNN::boost_rwnn(
            y ~ x, 
            n_hidden = param$n_hidden,
            lambda = c(param$lambda1, param$lambda2), 
            B = param$B, 
            epsilon = param$epsilon, 
            method = "l1", 
            type = "regression",
            ...
        )
    },
    predict = function(modelFit, newdata, preProc = NULL, submodels = NULL) {
        predict(object = modelFit, newdata = newdata) 
    }, 
    prob = NULL, 
    sort = NULL
)

set.seed(1)
tr <- sample(nrow(example_data), round(0.6 * nrow(example_data)))
example_train <- example_data[tr,]
example_val <- example_data[-tr,]

fit_control <- trainControl(
    method = "cv",
    number = 5,
    allowParallel = TRUE,
    verboseIter = TRUE
)

optimal_boost_rwnn <- train(
    y ~ ., 
    data = example_train, 
    method = lp_boostrwnn, 
    preProc = c("center", "scale"),
    tuneLength = 3,
    trControl = fit_control
)

plot(optimal_boost_rwnn)
```

## License

This project is licensed under the MIT License.
