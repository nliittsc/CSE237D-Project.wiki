
### Motivation
One of the main difficulties of estimating accurate blood pressure readings from finger-tip based PPG sensors is that such sensors are highly susceptible to motion artifacts. Moreover, the blood pressure sensor relies on a small applied force sensor, in order to estimate changes in the oscillation amplitudes of the PPG. The amount of force being applied, in conjunction with the oscillation amplitudes of the PPG sensor, theoretically and practically correlate with an individual's systolic and diastolic blood pressure. Unfortunately, the sensitivity of the sensors requires careful data preprocessing and accurate algorithms.

### Algorithms
Beyond reproducing the work of [Chandrasekhar et al.](https://stm.sciencemag.org/content/scitransmed/10/431/eaap8674.full.pdf) (citation needed), we also endeavor to apply [probabilistic generative models](https://en.wikipedia.org/wiki/Generative_model), which can be used to partition individuals into classes representing their 'average' blood pressure, conditional on the data observed by our device.

#### Hidden Markov Model (tentative)

The Hidden Markov Model (HMM)[1] is a well known blackbox probabilistic generative model for a sequence of time indexed observations: `X[1], X[2], ..., X[T]`, where each `X[t]` represents an observation made at time `t`. The HMM assumes that that there is a discrete set of 'latent' (hidden) states `Z[1],...,Z[T]` occurring at each time step, which directly influence in how the observations `X[1],...,X[T]` are generated. In its simplest form, the HMM is a [1st order Markov model](https://en.wikipedia.org/wiki/Markov_model), in that, conditional on the state `Z[t]`, the observation `X[t]` is conditionally independent from the rest of the time series. That is, if `P(X[1],...,X[T])` is the probability distribution of the observations `X[1],...,X[T]`, and `P(X[t] | X[1],...,X[t-1])` is the probability we observe `X[t]` at time `t`, given the previous observations, then this depedendency vanishes given `Z[t]`: 

* I.e., we have `P(X[t]| Z[t], X[1],...,X[t]) = P(X[t] | Z[t])`

Note that more complicated dependencies can be expressed beyond a 1st order relationship.

The Hidden Markov Model is dictated a transition probability matrix `A` and a function `B` which estimates the probability we make an observation at a particular time step, given its state: `B_j(X[t]) = P(X[t] | Z[t] = j)`. Thus the goal of the algorithm is to learn the parameters `A` and `B`, for reasons illustrated below.

##### Application

In our world, the observations `X[1],...,X[T]` are measurements from the device, namely PPG and applied force signals, or their corresponding statistics, and in some sense, we can imagine the hidden states `Z[1],...,Z[T]` are related to a patient's blood pressure. Intrinsically, we aren't interested in modeling the data for its own sake, but rather assume that there are subtle, but observable, differences in the measurements of someone with low blood pressure, elevated, or high blood pressure. Since the Hidden Markov Model is fully generative, given a learned HMM parameters `A` and `B`. Thus, given the transition matrix `A` and the emission probabilities `B`, we can compute the probability of observing a set of data:

* This probability is called the 'probability of the evidence' and can be written as: `P(X[1],...,X[T] | A, B)`

The crux of this quantity is that we can learn Hidden Markov Models `M_low = (A, B)` and `M_high = (A', B')` on (for example) measurements from people who have low blood pressure, and people who have high blood pressure, then given a *new* set of measurements `X'[1], ..., X'[T]`, we can then compute the probability (ratio) indicating which model was more likely to generate the data:

* `Probability Ratio = P(X'[1],...,X'[T] | M_low) / P(X'[1],...,X'[T] | M_high)`
* If `Probability Ratio > 1`, then we classify the individual as having low or normal blood pressure, and if `Probability ratio < 1`, then we classify the individual has having high blood pressure.

This calculation can be made precise in the sense that it is well supported by the underlying theory. Moreover, it can be generalized to multiple models: if `N` is the number of HMMs (classes) we are interested in, then we can calculate the probability each model `M[1], M[2],...,M[N]` generated the sequence `X'[1],...,X'[T]`, and compute the probability that our individual belongs to each class. 

#### Advantages of Hidden Markov Models

1. HMMs are well established for modeling time series data, noisy sensor measurements, which comprise our data.
2. Because a HMM is complete determined by its transition probability matrix `A`, and its observation model `B`, they have a fairly compact representation, when compared to other modern machine learning methods.
3. Hidden Markov Models have a strong Bayesian interpretation, which implies that they can be used to calculate probabilities of various quantities of interest, such as blood pressure class membership, and how likely it is one belongs to that class. I.e., a HMM can be explicit about its uncertainties.
4. Hidden Markov Models train and do inference extremely quickly. E.g., if we assume there are `K` hidden states, and we have `T` measurements, an inference can be made in at most `O(T*K^2)` time. Since usually `K` is fixed, this implies linear time evaluation: `O(T)`.


### References

[1] Kevin P. Murphy. 2012. Machine Learning: A Probabilistic Perspective. The MIT Press.