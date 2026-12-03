import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from scipy import stats
from scipy.optimize import brentq
from scipy.stats import norm, chi2


# Calculate two-proportion z-test
def calculate_z_test(success_a, total_a, success_b, total_b):

    if total_a <= 0 or total_b <= 0:
        return 1.0, 0.0

    if success_a < 0 or success_b < 0:
        return 1.0, 0.0

    if success_a > total_a or success_b > total_b:
        return 1.0, 0.0

    p_a = success_a / total_a
    p_b = success_b / total_b

    pooled = (success_a + success_b) / (total_a + total_b)

    se = np.sqrt(
        pooled * (1 - pooled) *
        (1 / total_a + 1 / total_b)
    )

    if se == 0:
        return 1.0, 0.0

    z = (p_b - p_a) / se

    p_value = 2 * (1 - norm.cdf(abs(z)))

    return p_value, z


# Calculate confidence interval
def calculate_confidence_interval(
    success_a, total_a, success_b, total_b
):

    p_a = success_a / total_a
    p_b = success_b / total_b

    difference = p_b - p_a

    se = np.sqrt(
        (p_a * (1 - p_a) / total_a) +
        (p_b * (1 - p_b) / total_b)
    )

    lower = difference - 1.96 * se
    upper = difference + 1.96 * se

    return lower, upper
  def aa_testing():

    st.header("A/A Testing Simulator")

    st.write(
        "Test two identical versions to understand "
        "how false positives occur."
    )

    visitors = st.slider(
        "Visitors in each group",
        100,
        10000,
        1000,
        key="aa_visitors"
    )

    conversion_rate = st.slider(
        "Actual conversion rate (%)",
        1.0,
        50.0,
        10.0,
        key="aa_rate"
    )

    simulations = st.slider(
        "Number of simulations",
        100,
        5000,
        1000,
        key="aa_simulations"
    )

    if st.button("Run A/A Simulation"):

        rate = conversion_rate / 100

        false_positives = 0
        p_values = []

        for _ in range(simulations):

            success_a = np.random.binomial(
                visitors, rate
            )

            success_b = np.random.binomial(
                visitors, rate
            )

            p_value, _ = calculate_z_test(
                success_a,
                visitors,
                success_b,
                visitors
            )

            p_values.append(p_value)

            if p_value < 0.05:
                false_positives += 1

        false_rate = (
            false_positives / simulations
        ) * 100

        col1, col2 = st.columns(2)

        col1.metric(
            "False Positives",
            false_positives
        )

        col2.metric(
            "False Positive Rate",
            f"{false_rate:.2f}%"
        )

        st.plotly_chart(
            px.histogram(
                x=p_values,
                nbins=30,
                title="Distribution of P-values"
            ),
            use_container_width=True
        )

        st.info(
            "Both groups were identical. "
            "A result with p-value below 0.05 "
            "is a false positive in this simulation."
        )

        st.write(
            "Expected false positive rate: approximately 5%"
        )
      def srm_detection():

    st.header("Sample Ratio Mismatch Detector")

    st.write(
        "Check whether visitors were distributed "
        "according to the expected ratio."
    )

    col1, col2 = st.columns(2)

    with col1:
        visitors_a = st.number_input(
            "Visitors in Group A",
            min_value=0,
            value=700,
            key="srm_a"
        )

    with col2:
        visitors_b = st.number_input(
            "Visitors in Group B",
            min_value=0,
            value=300,
            key="srm_b"
        )

    expected_a = st.slider(
        "Expected percentage for A",
        1,
        99,
        50,
        key="srm_expected"
    )

    expected_b = 100 - expected_a

    st.write(
        f"Expected distribution: "
        f"A = {expected_a}%, B = {expected_b}%"
    )

    if st.button("Detect SRM"):

        total = visitors_a + visitors_b

        if total == 0:
            st.error("Enter at least one visitor.")
            return

        observed = [
            visitors_a,
            visitors_b
        ]

        expected = [
            total * expected_a / 100,
            total * expected_b / 100
        ]

        chi_square = sum(
            (o - e) ** 2 / e
            for o, e in zip(observed, expected)
        )

        p_value = chi2.sf(chi_square, df=1)

        st.metric(
            "Chi-square statistic",
            f"{chi_square:.3f}"
        )

        st.metric(
            "SRM p-value",
            f"{p_value:.6f}"
        )

        if p_value < 0.001:
            st.error(
                "SRM DETECTED! The visitor distribution "
                "differs significantly from the expected ratio."
            )

        else:
            st.success(
                "No statistically significant SRM detected."
            )

        comparison = pd.DataFrame({
            "Group": ["A", "B"],
            "Observed": observed,
            "Expected": expected
        })

        st.plotly_chart(
            px.bar(
                comparison,
                x="Group",
                y=["Observed", "Expected"],
                barmode="group",
                title="Observed vs Expected Visitors"
            ),
            use_container_width=True
        )

        st.caption(
            "A non-significant result does not prove "
            "that the assignment system is error-free."
        )
      def calculate_power(p1, p2, sample_size, alpha=0.05):

    p_bar = (p1 + p2) / 2

    se_null = np.sqrt(
        2 * p_bar * (1 - p_bar) / sample_size
    )

    se_alt = np.sqrt(
        (
            p1 * (1 - p1) +
            p2 * (1 - p2)
        ) / sample_size
    )

    if se_null == 0 or se_alt == 0:
        return 0.0

    critical = norm.ppf(1 - alpha / 2) * se_null

    difference = abs(p2 - p1)

    power = (
        norm.sf((critical - difference) / se_alt)
        +
        norm.cdf((-critical - difference) / se_alt)
    )

    return float(np.clip(power, 0, 1))


def power_mde_planner():

    st.header("Statistical Power & MDE Planner")

    st.write(
        "Plan your experiment before collecting data."
    )

    baseline = st.slider(
        "Current conversion rate (%)",
        1.0, 90.0, 10.0,
        key="power_baseline"
    )

    target = st.slider(
        "Target conversion rate (%)",
        1.1, 95.0, 12.0,
        key="power_target"
    )

    power_target = st.slider(
        "Desired statistical power (%)",
        50, 99, 80,
        key="power_desired"
    )

    alpha = st.selectbox(
        "Significance level",
        [0.01, 0.05, 0.10],
        index=1,
        key="power_alpha"
    )

    p1 = baseline / 100
    p2 = target / 100

    if st.button("Calculate Experiment Requirements"):

        if p1 == p2:
            st.error("Choose a different target conversion rate.")
            return

        if p1 <= 0 or p1 >= 1 or p2 <= 0 or p2 >= 1:
            st.error("Conversion rates must be between 0% and 100%.")
            return

        required_power = power_target / 100

        try:
            required_n = brentq(
                lambda n: calculate_power(
                    p1, p2, n, alpha
                ) - required_power,
                10,
                10000000
            )

            sample_size = int(np.ceil(required_n))

            col1, col2 = st.columns(2)

            col1.metric(
                "Visitors per group",
                f"{sample_size:,}"
            )

            col2.metric(
                "Total visitors required",
                f"{sample_size * 2:,}"
            )

            st.success(
                f"Approximately {sample_size:,} visitors "
                "are needed in each group."
            )

            st.write("### Power vs Sample Size")

            sizes = np.linspace(
                max(10, sample_size // 5),
                sample_size * 2,
                50
            )

            powers = [
                calculate_power(
                    p1, p2, n, alpha
                ) * 100
                for n in sizes
            ]

            df = pd.DataFrame({
                "Visitors per group": sizes,
                "Statistical Power": powers
            })

            st.plotly_chart(
                px.line(
                    df,
                    x="Visitors per group",
                    y="Statistical Power",
                    title="How Sample Size Affects Statistical Power"
                ),
                use_container_width=True
            )

            st.write("### MDE Calculator")

            sample = st.number_input(
                "Available visitors per group",
                min_value=10,
                value=sample_size,
                key="mde_sample"
            )

            def objective(effect):
                return (
                    calculate_power(
                        p1,
                        p1 + effect,
                        sample,
                        alpha
                    ) - required_power
                )

            max_effect = 0.999 - p1

            try:
                mde = brentq(
                    objective,
                    0.000001,
                    max_effect
                )

                st.metric(
                    "Minimum Detectable Effect",
                    f"{mde * 100:.2f} percentage points"
                )

                st.metric(
                    "Minimum Detectable Conversion Rate",
                    f"{(p1 + mde) * 100:.2f}%"
                )

            except ValueError:
                st.warning(
                    "The available sample size may be "
                    "insufficient to achieve the selected power "
                    "within the valid conversion-rate range."
                )

        except ValueError:
            st.error("Unable to calculate sample size.")
def peeking_simulator():

    st.header("Early Stopping / Peeking Simulator")

    st.write(
        "Compare a fixed-duration experiment with one "
        "where results are repeatedly checked."
    )

    sample_size = st.slider(
        "Total visitors per group",
        100,
        10000,
        2000,
        key="peek_sample"
    )

    conversion_rate = st.slider(
        "Actual conversion rate (%)",
        1.0,
        50.0,
        10.0,
        key="peek_rate"
    )

    experiments = st.slider(
        "Number of simulated experiments",
        100,
        3000,
        1000,
        key="peek_experiments"
    )

    looks = st.slider(
        "Number of times results are checked",
        2,
        20,
        10,
        key="peek_looks"
    )

    if st.button("Run Peeking Simulation"):

        rate = conversion_rate / 100

        fixed_false = 0
        peek_false = 0

        checkpoints = np.linspace(
            0.1, 1.0, looks
        )

        incremental = np.diff(
            np.concatenate(([0], checkpoints))
        )

        for _ in range(experiments):

            # Fixed-duration experiment
            a = np.random.binomial(
                sample_size, rate
            )

            b = np.random.binomial(
                sample_size, rate
            )

            fixed_p, _ = calculate_z_test(
                a, sample_size,
                b, sample_size
            )

            if fixed_p < 0.05:
                fixed_false += 1

            # Repeatedly check cumulative results
            cumulative_a = 0
            cumulative_b = 0
            found_significance = False

            for fraction in incremental:

                new_n = max(
                    1,
                    int(round(sample_size * fraction))
                )

                new_a = np.random.binomial(
                    new_n, rate
                )

                new_b = np.random.binomial(
                    new_n, rate
                )

                cumulative_a += new_a
                cumulative_b += new_b

                cumulative_n = (
                    cumulative_a + 0
                )

                cumulative_total = (
                    int(round(sample_size * sum(incremental[:list(incremental).index(fraction)+1])))
                )

                # Use the accumulated visitor count
                p_value, _ = calculate_z_test(
                    cumulative_a,
                    cumulative_total,
                    cumulative_b,
                    cumulative_total
                )

                if p_value < 0.05:
                    found_significance = True
                    break

            if found_significance:
                peek_false += 1

        fixed_rate = fixed_false / experiments * 100
        peek_rate = peek_false / experiments * 100

        st.subheader("Simulation Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Fixed-duration false positives",
            f"{fixed_rate:.2f}%"
        )

        col2.metric(
            "Peeking false positives",
            f"{peek_rate:.2f}%"
        )

        comparison = pd.DataFrame({
            "Method": [
                "Fixed Duration",
                "Repeated Peeking"
            ],
            "False Positive Rate": [
                fixed_rate,
                peek_rate
            ]
        })

        st.plotly_chart(
            px.bar(
                comparison,
                x="Method",
                y="False Positive Rate",
                title="Impact of Repeated Peeking"
            ),
            use_container_width=True
        )

        st.warning(
            "Repeatedly checking results and stopping when "
            "significance appears can inflate the false-positive "
            "rate. Use a pre-planned stopping rule or a "
            "sequential testing method."
        )
                   cumulative_n = 0

            for fraction in incremental:

                new_n = int(round(sample_size * fraction))

                if new_n <= 0:
                    continue

                cumulative_n += new_n

                new_a = np.random.binomial(new_n, rate)
                new_b = np.random.binomial(new_n, rate)

                cumulative_a += new_a
                cumulative_b += new_b

                p_value, _ = calculate_z_test(
                    cumulative_a,
                    cumulative_n,
                    cumulative_b,
                    cumulative_n
                )

                if p_value < 0.05:
                    found_significance = True
                    break
def recommendation_engine():

    st.header("Intelligent Experiment Recommendation")

    st.write(
        "Get an experiment decision based on "
        "statistical and practical significance."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Variant A")

        visitors_a = st.number_input(
            "Visitors in A",
            min_value=1,
            value=1000,
            key="rec_na"
        )

        conversions_a = st.number_input(
            "Conversions in A",
            min_value=0,
            value=100,
            key="rec_ca"
        )

    with col2:

        st.subheader("Variant B")

        visitors_b = st.number_input(
            "Visitors in B",
            min_value=1,
            value=1000,
            key="rec_nb"
        )

        conversions_b = st.number_input(
            "Conversions in B",
            min_value=0,
            value=125,
            key="rec_cb"
        )

    minimum_effect = st.number_input(
        "Minimum meaningful improvement (percentage points)",
        min_value=0.0,
        value=1.0,
        step=0.5,
        key="rec_mde"
    )

    planned_sample = st.number_input(
        "Planned visitors per group",
        min_value=1,
        value=1000,
        key="rec_planned"
    )

    if st.button("Generate Recommendation"):

        if (
            conversions_a > visitors_a
            or conversions_b > visitors_b
        ):
            st.error(
                "Conversions cannot exceed visitors."
            )
            return

        rate_a = conversions_a / visitors_a
        rate_b = conversions_b / visitors_b

        difference = (rate_b - rate_a) * 100

        p_value, z_score = calculate_z_test(
            conversions_a,
            visitors_a,
            conversions_b,
            visitors_b
        )

        lower, upper = calculate_confidence_interval(
            conversions_a,
            visitors_a,
            conversions_b,
            visitors_b
        )

        lower *= 100
        upper *= 100

        relative_lift = (
            (rate_b - rate_a) / rate_a * 100
            if rate_a > 0 else None
        )

        st.subheader("Experiment Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Conversion Rate A",
            f"{rate_a * 100:.2f}%"
        )

        col2.metric(
            "Conversion Rate B",
            f"{rate_b * 100:.2f}%"
        )

        col3.metric(
            "Absolute Improvement",
            f"{difference:+.2f} pp"
        )

        if relative_lift is not None:
            st.metric(
                "Relative Improvement",
                f"{relative_lift:+.2f}%"
            )

        st.write("### Statistical Analysis")

        st.write(f"P-value: `{p_value:.5f}`")

        st.write(
            f"95% Confidence Interval: "
            f"`[{lower:.2f}, {upper:.2f}]` percentage points"
        )

        significant = p_value < 0.05

        practical = difference >= minimum_effect

        enough_data = (
            visitors_a >= planned_sample
            and visitors_b >= planned_sample
        )

        ci_supports_positive = lower > 0

        ci_supports_meaningful = (
            lower >= minimum_effect
        )

        if significant and practical and enough_data:

            st.success(
                "RECOMMENDATION: CONSIDER IMPLEMENTING B"
            )

            st.write(
                "Variant B shows a statistically significant "
                "and practically meaningful improvement, "
                "and the planned sample size has been reached."
            )

        elif significant and not practical:

            st.warning(
                "RECOMMENDATION: REVIEW BUSINESS VALUE"
            )

            st.write(
                "The result is statistically significant, "
                "but the improvement does not meet your "
                "minimum practical-effect requirement."
            )

        elif significant and not enough_data:

            st.warning(
                "RECOMMENDATION: CHECK EXPERIMENT PLAN"
            )

            st.write(
                "The observed result is significant, but the "
                "planned sample size has not been reached."
            )

        elif not significant and not ci_supports_positive:

            st.info(
                "RECOMMENDATION: INCONCLUSIVE"
            )

            st.write(
                "There is insufficient evidence that B "
                "improves conversion over A."
            )

        else:

            st.info(
                "RECOMMENDATION: GATHER MORE DATA"
            )

            st.write(
                "The current result does not establish a "
                "reliable and meaningful improvement."
            )

        if ci_supports_meaningful:
            st.success(
                "The entire confidence interval exceeds "
                "your minimum meaningful improvement."
            )

        else:
            st.caption(
                "The confidence interval does not establish "
                "that the true improvement exceeds your "
                "minimum meaningful effect."
            )

        st.write("### Decision Factors")

        factors = pd.DataFrame({
            "Factor": [
                "Statistical Significance",
                "Practical Significance",
                "Planned Sample Size",
                "Confidence Interval Supports Improvement"
            ],
            "Result": [
                "Passed" if significant else "Not passed",
                "Passed" if practical else "Not passed",
                "Reached" if enough_data else "Not reached",
                "Passed" if ci_supports_positive else "Not passed"
            ]
        })

        st.dataframe(
            factors,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "This is a rule-based recommendation engine, "
            "not a machine-learning model. It assumes valid "
            "randomization and reliable experiment data."
        )
def render_improvements():

    st.title("Advanced Experiment Analysis")

    st.write(
        "Explore advanced statistical concepts "
        "through interactive simulations."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "A/A Testing",
        "SRM Detection",
        "Power & MDE",
        "Peeking Simulator",
        "AI Recommendations"
    ])

    with tab1:
        aa_testing()

    with tab2:
        srm_detection()

    with tab3:
        power_mde_planner()

    with tab4:
        peeking_simulator()

    with tab5:
        recommendation_engine()
