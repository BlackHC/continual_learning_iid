Here’s a self-contained write-up you can drop into a note.

---

# SGD, Temporal Order, and Exponential Forgetting

We want to understand:

1. How SGD “weights” samples over time when run on a sequence of examples.
2. How this looks in a toy 1D model.
3. How it looks in a continuous-time limit.
4. How to generalize it cleanly to deep models using Jacobians and Hessians.

The punchline is: in any region where the loss has positive curvature, the influence of an update at time \( t \) on parameters at time \( T \) decays roughly **exponentially in \( (T-t) \)**—direction-wise in parameter space. For iid data, that doesn’t bias toward “late samples” in expectation; for non-iid data, it does.

---

## 1. Setup: SGD on a time-indexed loss

Let \( \theta_t\in\mathbb{R}^d \) be parameters at (discrete) time \( t \). At each step,
\[
\theta_{t+1} = \theta_t - \eta \nabla_\theta \ell_t(\theta_t),
\]
where \( \ell_t \) is the (mini-batch) loss used at step \( t \). This could come from

* iid data: \( \ell_t(\theta) = \ell(\theta; x_t) \), with \( x_t \sim p \),
* or non-iid data: \( x_t \sim p_t \), so the loss distribution changes with time.

We’ll use this same form throughout and specialize as needed.

---

## 2. 1D toy example: explicit exponential forgetting

Take the simplest possible case:

* Scalar parameter \( \theta \in \mathbb{R} \),
* Quadratic loss at time \( t \):
  \[
  \ell_t(\theta) = \frac{a}{2}(\theta - b_t)^2,
  \]
  where \( b_t \) depends on the data at time \( t \) (non-stationary target).

Gradient:
\[
g_t(\theta) = \partial_\theta \ell_t(\theta) = a(\theta - b_t).
\]

Constant-step SGD:
\[
\theta_{t+1} = \theta_t - \eta g_t(\theta_t)
= \theta_t - \eta a(\theta_t - b_t)
= (1-\eta a)\theta_t + \eta a b_t.
\]

Unroll this recurrence up to time \( T \). First two steps:
\[
\theta_2 = (1-\eta a)\theta_1 + \eta a b_1,
\]
\[
\theta_3 = (1-\eta a)\theta_2 + \eta a b_2
= (1-\eta a)^2 \theta_1 + \eta a(1-\eta a)b_1 + \eta a b_2.
\]

Continuing by induction gives
\[
\theta_T = (1-\eta a)^T \theta_0 + \eta a \sum_{t=1}^T (1-\eta a)^{T-t} b_t.
\]

Interpretation:

* The contribution of \( b_t \) to \( \theta_T \) is weighted by
  \[
  w_t \propto (1-\eta a)^{T-t}.
  \]
* So older steps (\( t \) small) have exponentially smaller influence on the final parameter than recent steps (large \( t \)).

In other words, **even with a single pass**, constant-step SGD on this toy model behaves as if it were minimizing a **recency-weighted objective**:
\[
\tilde L_T(\theta) \propto \sum_{t=1}^T \underbrace{(1-\eta a)^{T-t}}_{w_t} \mathbb{E}[\ell_t(\theta)].
\]

That’s the scalar version of “exponential forgetting.”

---

## 3. Continuous-time limit: ODE and linear response

It’s often useful to look at the small-step, continuous-time limit.

### 3.1 Gradient flow

Suppose we’re in the iid case and consider the *population* risk
\[
L(\theta) = \mathbb{E}_{x\sim p}[\ell(\theta; x)].
\]

Gradient descent with small step \( \eta \) approximates the ODE
\[
\frac{d\theta}{dt} = -\nabla_\theta L(\theta(t)).
\]

For non-iid data with time-varying distribution \( p_t \), you get a time-dependent objective:
\[
L_t(\theta) = \mathbb{E}_{x\sim p_t}[\ell(\theta;x)],
\]
and the limiting ODE is
\[
\frac{d\theta}{dt} = -\nabla_\theta L_t(\theta(t)),
\]
a gradient flow on a *moving* landscape.

### 3.2 Perturbing the trajectory: linear response

To talk about “influence of a change at time \( s \) on \( \theta(T) \)”, we linearize the dynamics.

Let \( \theta(t) \) solve the ODE, and consider a small perturbation \( \delta\theta(t) \). Linearizing the flow gives
\[
\frac{d}{dt}\delta\theta(t)
= -H_t(\theta(t))\delta\theta(t),
\]
where \( H_t(\theta) = \nabla_\theta^2 L_t(\theta) \) is the Hessian of the (possibly time-dependent) objective at the current point.

This is a linear ODE. Its solution from time \( s \) to time \( T \) is
\[
\delta\theta(T)
= \mathcal{T} \exp\left(-\int_s^T H_\tau(\theta(\tau))\,d\tau\right) \delta\theta(s),
\]
where \( \mathcal{T} \) denotes time ordering.

A few key points:

* If in some subspace we have **uniform positive curvature**:
  \[
  \forall \tau\in[s,T]:\quad
  v^\top H_\tau(\theta(\tau)) v \ge \mu |v|^2 \quad (\mu>0),
  \]
  then along that direction \( v \),
  \[
  |\delta\theta(T)\cdot v|
  \lesssim e^{-\mu (T-s)} |\delta\theta(s)\cdot v|.
  \]
* So in well-curved directions, the effect of a perturbation at time \( s \) on \( \theta(T) \) decays **exponentially in \( (T-s) \)**.

This is the continuous-time analogue of the scalar \( (1-\eta a)^{T-t} \) story, but now matrix-valued and direction-dependent.

---

## 4. General discrete-time argument via Jacobians (no sleight of hand)

The cleanest general statement comes directly from the **Jacobian of the exact SGD map**, without pretending the whole loss is globally quadratic.

### 4.1 Exact SGD map and its Jacobian

Recall:
\[
\theta_{t+1} = F_t(\theta_t)
:= \theta_t - \eta \nabla_\theta \ell_t(\theta_t).
\]

The Jacobian of this map with respect to \( \theta_t \) is
\[
J_t(\theta_t)
:= \frac{\partial \theta_{t+1}}{\partial \theta_t}
= I - \eta \nabla_\theta^2 \ell_t(\theta_t)
= I - \eta H_t.
\]
This is **exact**: it’s just the identity minus step size times the Hessian at that step.

Now consider the composition from \( \theta_t \) to \( \theta_T \):
\[
\theta_T
= F_{T-1}\circ F_{T-2} \circ \dots \circ F_t(\theta_t).
\]

By the chain rule, the Jacobian of \( \theta_T \) w.r.t. \( \theta_t \) is
\[
\frac{\partial \theta_T}{\partial \theta_t}
= J_{T-1}(\theta_{T-1})
\cdots
J_t(\theta_t)
= \prod_{k=t}^{T-1} (I - \eta H_k).
\]

So if you perturb \( \theta_t \) by a small \( \delta\theta_t \), then to first order
\[
\delta\theta_T \approx
\left(\prod_{k=t}^{T-1} (I - \eta H_k)\right)\delta\theta_t.
\]

### 4.2 Influence of the loss/gradient at step \( t \)

Now focus on the influence of **the loss at time \( t \)**, i.e. the mini-batch sampled at step \( t \).

Suppose we slightly change that loss, so that the gradient at step \( t \) changes from \( g_t \) to \( g_t + \delta g_t \). Then
\[
\theta_{t+1}' = \theta_t - \eta (g_t + \delta g_t)
= \theta_{t+1} - \eta \delta g_t.
\]

So the perturbation right after step \( t \) is
\[
\delta\theta_{t+1}
= \theta_{t+1}' - \theta_{t+1}
= -\eta \delta g_t.
\]

From step \( t+1 \) onward, we propagate this perturbation using the Jacobians:
\[
\delta\theta_T \approx
\left(\prod_{k=t+1}^{T-1} (I - \eta H_k)\right)\delta\theta_{t+1}
= -\eta \left(\prod_{k=t+1}^{T-1} (I - \eta H_k)\right)\delta g_t.
\]

Define the **influence kernel** from step \( t \) to \( T \):
\[
W_{t\to T} := \prod_{k=t+1}^{T-1} (I - \eta H_k).
\]

Then
\[
\delta\theta_T \approx -\eta W_{t\to T} \delta g_t.
\]

This is the general version of our scalar weight \( (1-\eta a)^{T-t} \): a matrix that damps earlier gradient perturbations as they are transported through the sequence of Jacobians.

### 4.3 Exponential forgetting along curvature directions

Assume we’re in a “stable” region where each Hessian is PSD and bounded:
\[
0 \preceq H_k \preceq L I,\quad \eta L < 2.
\]

Then the eigenvalues of each factor
\[
I - \eta H_k
\]
lie in \( [1-\eta L,1] \subset (-1,1] \). Consider some direction \( v \) in parameter space. Along that direction, each factor contracts by some scalar
\[
(I - \eta H_k) v = (1 - \eta \lambda_k(v)) v,
\]
where \( \lambda_k(v) \) is the curvature in that direction at step \( k \).

If for a subspace we have a **uniform lower curvature bound** (\( \lambda_k(v)\ge\mu>0 \)), then for that \( v \):
\[
\big|W_{t\to T} v\big|
= \left|\prod_{k=t+1}^{T-1} (I - \eta H_k)v\right|
\lesssim (1 - \eta\mu)^{T-t-1}|v|,
\]
i.e. exponential decay in the “age” \( (T-t) \).

So:

* Along well-curved directions, the influence of step \( t \) on \( \theta_T \) decays exponentially in \( (T-t) \).
* Along flatter directions (small curvature), the decay is slower (eigenvalues closer to 1); in perfectly flat directions, there is no forgetting.

This is now a *rigorous* version of the earlier 1D story, derived directly from the exact SGD dynamics + first-order perturbation analysis, with no “mystery expansion point.”

---

## 5. IID vs non-IID data in this picture

Finally, how does this relate to iid vs non-iid training?

### 5.1 IID case

If each mini-batch is drawn iid from a fixed distribution \( p \):

* each \( g_t \) is an unbiased estimate of \( \nabla L(\theta_t) \), where \( L \) is the *same* objective at all times;
* there is no special “late vs early” marginal—every step sees the same data distribution.

The Jacobian product \( W_{t\to T} \) still tells you that *noise* from early steps is damped over time, especially in curved directions. But in expectation, each example is symmetric: the **distribution over sequences** is exchangeable, so there is no bias toward later data points in the sense of “later marginals matter more,” because there’s only one marginal.

The exponential forgetting is about *how SGD tracks the gradient field*, not about preferring later samples.

### 5.2 Non-IID case

If the data distribution changes over time, \( x_t\sim p_t \), then

* each step sees a different objective \( L_t(\theta) \),
* the gradient field and Hessians \( H_t \) evolve with \( t \),
* the SGD trajectory is effectively minimizing a **time-weighted mixture** of these objectives.

Because earlier gradient information is exponentially damped in curved directions via \( W_{t\to T} \), the final parameters \( \theta_T \) are biased toward fitting the **later** distributions \( p_t \) more strongly than the earlier ones (all else equal). That’s your intuition that “the marginal distribution of later samples has more influence.”

---

That’s the full story:

1. 1D quadratic ⇒ explicit scalar exponential weights.
2. Continuous-time limit ⇒ linear response ODE with matrix exponential and exponential decay under positive curvature.
3. General discrete-time SGD ⇒ influence kernel \( W_{t\to T} = \prod (I-\eta H_k) \), giving direction-wise exponential forgetting in curved directions, and a clean iid vs non-iid interpretation.
