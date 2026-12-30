"use strict";
/* Derivations to work through one step at a time. Each step: a question, then the line, then the reason. */
const R_ = String.raw;
const DERIVE = {
  contraction: { title: "Why value iteration converges", intro: "Try each step on paper before you reveal it.", steps: [
    ["Write the difference of two backups at one pair $(s,a)$. What cancels?", R_`(\mathcal{T}Q_1 - \mathcal{T}Q_2)(s,a) = \gamma\, \mathbb{E}_{s'}\left[ \max_{a'} Q_1(s',a') - \max_{a'} Q_2(s',a') \right]`, "The reward is the same in both and drops out."],
    ["How can you bound the difference of two maxima?", R_`\left| \max_a f(a) - \max_a g(a) \right| \le \max_a |f(a) - g(a)|`, "Take the maximiser $a^*$ of $f$. Then $f(a^*) - \\max g \\le f(a^*) - g(a^*)$. The other sign follows by symmetry."],
    ["What does the expectation over $s'$ do to the largest error?", R_`\left| \mathbb{E}_{s'}[\,\cdot\,] \right| \le \max_{s',a'} |Q_1 - Q_2| = \|Q_1 - Q_2\|_\infty`, "An average is never larger than the maximum."],
    ["Put the pieces together.", R_`\|\mathcal{T}Q_1 - \mathcal{T}Q_2\|_\infty \le \gamma \|Q_1 - Q_2\|_\infty`, "Each sweep shrinks the distance to the fixed point $Q^*$ by at least $\\gamma$."]] },
  lambda: { title: "From n-step returns to a sum of surprises", intro: "The result returns as GAE in Lesson 4.", steps: [
    ["Write the two-step return minus $V(s_t)$ using TD errors.", R_`G_t^{(2)} - V(s_t) = \delta_t + \gamma \delta_{t+1}`, "$\\delta_t + \\gamma\\delta_{t+1} = r_t + \\gamma V_{t+1} - V_t + \\gamma r_{t+1} + \\gamma^2 V_{t+2} - \\gamma V_{t+1}$. The terms with $V_{t+1}$ cancel."],
    ["Generalise to $n$ steps.", R_`G_t^{(n)} - V(s_t) = \sum_{k=0}^{n-1} \gamma^k \delta_{t+k}`, "The sum telescopes: every intermediate value appears once with each sign."],
    ["Insert this into $G^\\lambda_t = (1-\\lambda)\\sum_n \\lambda^{n-1} G^{(n)}_t$. Which $n$ contain $\\delta_{t+k}$?", R_`G_t^\lambda - V(s_t) = \sum_{k \ge 0} \gamma^k \delta_{t+k}\; (1-\lambda) \sum_{n \ge k+1} \lambda^{n-1}`, "$\\delta_{t+k}$ appears in every return with $n \\ge k+1$. Swap the order of the sums."],
    ["Evaluate the geometric series.", R_`(1-\lambda)\sum_{n \ge k+1} \lambda^{n-1} = \lambda^k \quad\Rightarrow\quad G_t^\lambda - V(s_t) = \sum_{k \ge 0} (\gamma\lambda)^k \delta_{t+k}`, "An exponentially fading memory of surprises."]] },
  pg: { title: "The policy gradient theorem", intro: "The most important derivation of the course. Do it once by hand.", steps: [
    ["Write $J(\\theta)$ as an integral over trajectories and take the gradient. Where does $\\theta$ appear?", R_`\nabla_\theta J = \int \nabla_\theta p_\theta(\tau)\, R(\tau)\, d\tau`, "Only in the distribution, not in the return."],
    ["This is not an expectation, so it cannot be sampled. Turn it into one.", R_`\nabla_\theta J = \int p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)\, d\tau = \mathbb{E}_\tau\left[ \nabla_\theta \log p_\theta(\tau)\, R(\tau) \right]`, "The log-derivative trick: $\\nabla p = p\\, \\nabla \\log p$."],
    ["Factorise $p_\\theta(\\tau)$. Which factors survive the gradient of the logarithm?", R_`\nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)`, "Start distribution and dynamics do not depend on $\\theta$. That is why no model is needed."],
    ["Rewards before time $t$ cannot depend on $a_t$. Why do they drop out?", R_`\mathbb{E}_{a \sim \pi}\left[ \nabla_\theta \log \pi_\theta(a \mid s) \right] = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0`, "Multiply by any quantity fixed before $a_t$ and the term still averages to zero. The same fact allows baselines."],
    ["What remains, after averaging over the future?", R_`\nabla_\theta J = \mathbb{E}\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, Q^\pi(s_t, a_t) \right]`, "Shown here without the factor $\\gamma^t$ that nearly all implementations leave out."]] },
  tilt: { title: "The best policy within a trust region", intro: "For one state, maximise the expected advantage and pay for the KL from new to old.", steps: [
    ["Write the objective with a price $1/\\eta$ for the KL divergence.", R_`\max_{\pi'} \sum_a \pi'(a) A(a) - \frac{1}{\eta} \sum_a \pi'(a) \log \frac{\pi'(a)}{\pi(a)}`, "The new policy is the variable, so it stands first in the KL."],
    ["Add a multiplier $\\mu$ for $\\sum_a \\pi'(a) = 1$ and differentiate with respect to $\\pi'(a)$.", R_`A(a) - \frac{1}{\eta}\left( \log \frac{\pi'(a)}{\pi(a)} + 1 \right) - \mu = 0`, "Remember that $\\frac{d}{dx} x \\log x = \\log x + 1$."],
    ["Solve for $\\pi'(a)$.", R_`\pi'(a) = \pi(a)\, e^{\eta A(a)}\, e^{-1-\eta\mu}`, "The last factor does not depend on the action. It is the normaliser."],
    ["State the result.", R_`\pi'(a) = \frac{\pi(a)\, e^{\eta A(a)}}{\sum_b \pi(b)\, e^{\eta A(b)}}`, "An exponential tilt of the old policy. With a uniform prior and $Q/\\alpha$ it is SAC, with a language model and $r/\\beta$ it is RLHF."]] },
  rlhf: { title: "The optimal language model, in closed form", intro: "Fix one prompt and leave $x$ out of the notation.", steps: [
    ["Combine reward and KL into a single sum over answers.", R_`J(\pi) = \sum_y \pi(y)\left[ r(y) - \beta \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} \right]`, "Both terms are expectations under $\\pi$."],
    ["Define $\\pi^* = \\pi_{\\text{ref}}\\, e^{r/\\beta}/Z$ and express $r(y)$ through it.", R_`r(y) = \beta \log \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \log Z`, "Take the logarithm and solve for $r$. DPO starts from exactly this line."],
    ["Substitute. What happens to $\\pi_{\\text{ref}}$?", R_`J(\pi) = \sum_y \pi(y) \left[ \beta \log Z - \beta \log \frac{\pi(y)}{\pi^*(y)} \right]`, "The reference cancels between the two logarithms."],
    ["Recognise the remaining sum.", R_`J(\pi) = \beta \log Z - \beta\, D_{\mathrm{KL}}(\pi \,\|\, \pi^*)`, "The KL divergence is zero only at $\\pi = \\pi^*$, so this is the unique optimum, and its value is $\\beta \\log Z$."]] },
  dpo: { title: "DPO in four lines", intro: "The trick is to use the previous result backwards.", steps: [
    ["Express the reward through the optimal policy.", R_`r(x,y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)`, "Every policy is optimal for some reward."],
    ["$Z(x)$ cannot be computed. Which quantity does not need it?", R_`r(x,y_w) - r(x,y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}`, "Both answers share the prompt, so $\\beta\\log Z(x)$ cancels in the difference."],
    ["Which model of preferences uses only this difference?", R_`P(y_w \succ y_l \mid x) = \sigma\left( r(x,y_w) - r(x,y_l) \right)`, "Bradley-Terry, the logistic model behind reward models and Elo."],
    ["Replace $\\pi^*$ by the model you train and write the negative log-likelihood.", R_`L(\theta) = -\mathbb{E}\left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log \frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)} \right) \right]`, "A classification loss. No sampling, no critic, no separate reward model."]] },
  rloo: { title: "Why the group mean is a fair baseline", intro: "The group mean contains the answer itself. Does that bias the gradient?", steps: [
    ["Split the group mean into answer $i$ and the others.", R_`\bar r = \frac{1}{G} r_i + \frac{G-1}{G}\, \bar r_{-i}`, "$\\bar r_{-i}$ is the mean of the other $G-1$ answers."],
    ["Subtract it from $r_i$.", R_`r_i - \bar r = \frac{G-1}{G}\left( r_i - \bar r_{-i} \right)`, "Collect the terms with $r_i$: $1 - \\frac1G = \\frac{G-1}{G}$."],
    ["Is $\\bar r_{-i}$ a valid baseline for answer $i$?", R_`\mathbb{E}\left[ \bar r_{-i}\, \nabla_\theta \log \pi_\theta(y_i) \right] = \mathbb{E}[\bar r_{-i}]\; \mathbb{E}\left[ \nabla_\theta \log \pi_\theta(y_i) \right] = 0`, "The answers are sampled independently, and the score has mean zero."],
    ["Conclude.", R_`\mathbb{E}\left[ (r_i - \bar r)\, \nabla \log \pi_\theta(y_i) \right] = \frac{G-1}{G}\, \nabla_\theta J`, "The direction is right, and the constant goes into the learning rate. Dividing by the standard deviation, as GRPO does, is a different matter."]] },
};
function mountDerive(el, id) {
  const d = DERIVE[id]; let k = 0; const list = h("ol"), btn = h("button", { class: "main", type: "button" }), all = h("button", { type: "button", onclick: () => { while (k < d.steps.length) reveal(); ask(); } }, "Show everything"), q = h("p", { class: "ask" });
  const reveal = () => { const [a, f, w] = d.steps[k++]; list.append(h("li", { html: `<p class="was">${tx(a)}</p><div class="eq">${tex(f, true)}</div><p>${tx(w)}</p>` })); };
  const ask = () => { if (k < d.steps.length) { q.innerHTML = tx(d.steps[k][0]); btn.textContent = "Reveal this step"; } else { q.innerHTML = "Done. Can you do it again without looking?"; btn.textContent = "Start over"; all.hidden = true; } };
  btn.onclick = () => { if (k >= d.steps.length) { k = 0; list.replaceChildren(); all.hidden = false; } else reveal(); ask(); }; ask();
  el.replaceChildren(h("section", { class: "derive" }, h("h3", {}, d.title), h("p", { html: tx(d.intro) }), list, q, h("div", { class: "row" }, btn, all)));
}
