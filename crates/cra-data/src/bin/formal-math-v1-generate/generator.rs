use crate::model::{
    BuiltDerivation, ExactValue as V, GraphNode, ProofGraph, Task, display_answer, display_scaled,
    format_linear, format_polynomial, leaf, node, rational,
};

fn push(nodes: &mut Vec<GraphNode>, id: &str, op: &str, deps: &[&str], value: V, work: &str) {
    nodes.push(node(id, op, deps, value, Some(work.to_owned())));
}

fn add_leaf(nodes: &mut Vec<GraphNode>, id: &str, value: V) {
    nodes.push(leaf(id, value));
}

fn finish(
    question: String,
    answer: V,
    nodes: Vec<GraphNode>,
    answer_node: &str,
) -> BuiltDerivation {
    BuiltDerivation {
        question,
        answer,
        graph: ProofGraph {
            nodes,
            answer_node: answer_node.to_owned(),
        },
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

fn fraction(n: i128, d: i128) -> V {
    assert_ne!(d, 0);
    let sign = if d < 0 { -1 } else { 1 };
    let common = gcd(n, d);
    rational((n / common * sign) as i64, (d.abs() / common) as i64)
}

fn fmt_fraction(n: i64, d: i64) -> String {
    if d == 1 {
        n.to_string()
    } else {
        format!("{n}/{d}")
    }
}

fn money(cents: i64) -> String {
    display_answer(&V::MoneyCents(cents))
}

pub fn derive(task: &Task) -> BuiltDerivation {
    let mut nodes = Vec::new();
    match task {
        Task::FractionAdd {
            a_num,
            a_den,
            b_num,
            b_den,
        } => {
            add_leaf(&mut nodes, "a", fraction(*a_num as i128, *a_den as i128));
            add_leaf(&mut nodes, "b", fraction(*b_num as i128, *b_den as i128));
            let numerator = a_num * b_den + b_num * a_den;
            let denominator = a_den * b_den;
            let answer = fraction(numerator as i128, denominator as i128);
            let explanation = match &answer {
                V::Rational {
                    numerator: n,
                    denominator: d,
                } => format!(
                    "Use the common denominator {denominator}: ({a_num} × {b_den} + {b_num} × {a_den})/{denominator} = {numerator}/{denominator}, which reduces to {}.",
                    fmt_fraction(*n, *d)
                ),
                _ => unreachable!(),
            };
            push(
                &mut nodes,
                "sum",
                "rational_add_reduce",
                &["a", "b"],
                answer.clone(),
                &explanation,
            );
            finish(
                format!(
                    "Add the exact fractions {} and {}. Give the result in lowest terms.",
                    fmt_fraction(*a_num, *a_den),
                    fmt_fraction(*b_num, *b_den)
                ),
                answer,
                nodes,
                "sum",
            )
        }
        Task::FractionMultiply {
            a_num,
            a_den,
            b_num,
            b_den,
        } => {
            add_leaf(&mut nodes, "a", fraction(*a_num as i128, *a_den as i128));
            add_leaf(&mut nodes, "b", fraction(*b_num as i128, *b_den as i128));
            let raw_n = a_num * b_num;
            let raw_d = a_den * b_den;
            let answer = fraction(raw_n as i128, raw_d as i128);
            let (reduced_n, reduced_d) = match &answer {
                V::Rational {
                    numerator,
                    denominator,
                } => (*numerator, *denominator),
                _ => unreachable!(),
            };
            let explanation = format!(
                "Multiply numerators and denominators: ({a_num} × {b_num})/({a_den} × {b_den}) = {raw_n}/{raw_d}; reduce to {}.",
                fmt_fraction(reduced_n, reduced_d)
            );
            push(
                &mut nodes,
                "product",
                "rational_multiply_reduce",
                &["a", "b"],
                answer.clone(),
                &explanation,
            );
            finish(
                format!(
                    "Multiply {} by {} and give the result in lowest terms.",
                    fmt_fraction(*a_num, *a_den),
                    fmt_fraction(*b_num, *b_den)
                ),
                answer,
                nodes,
                "product",
            )
        }
        Task::DecimalAdd {
            left_milli,
            right_milli,
        } => {
            add_leaf(&mut nodes, "left", V::DecimalMilli(*left_milli));
            add_leaf(&mut nodes, "right", V::DecimalMilli(*right_milli));
            let total = left_milli + right_milli;
            let answer = V::DecimalMilli(total);
            let explanation = format!(
                "Align the thousandths and add: {} + {} = {}.",
                display_scaled(*left_milli, 3),
                display_scaled(*right_milli, 3),
                display_scaled(total, 3)
            );
            push(
                &mut nodes,
                "sum",
                "decimal_milli_add",
                &["left", "right"],
                answer.clone(),
                &explanation,
            );
            finish(
                format!(
                    "Add {} and {} exactly. Write the answer as a decimal with three places.",
                    display_scaled(*left_milli, 3),
                    display_scaled(*right_milli, 3)
                ),
                answer,
                nodes,
                "sum",
            )
        }
        Task::PercentOfMoney {
            amount_cents,
            percent_basis_points,
        } => {
            add_leaf(&mut nodes, "amount", V::MoneyCents(*amount_cents));
            add_leaf(&mut nodes, "rate", V::Integer(*percent_basis_points));
            let cents = amount_cents * percent_basis_points / 10_000;
            let answer = V::MoneyCents(cents);
            push(
                &mut nodes,
                "percentage",
                "money_times_basis_points",
                &["amount", "rate"],
                answer.clone(),
                &format!(
                    "Convert {} basis points to {}%, then calculate {} × {} = {}.",
                    percent_basis_points,
                    display_scaled(*percent_basis_points * 10, 3),
                    money(*amount_cents),
                    display_scaled(*percent_basis_points, 4),
                    money(cents)
                ),
            );
            finish(
                format!(
                    "Find {}% of {}. Give the exact amount in dollars and cents.",
                    display_scaled(*percent_basis_points * 10, 3),
                    money(*amount_cents)
                ),
                answer,
                nodes,
                "percentage",
            )
        }
        Task::ExpandBinomials { a, b, c, d } => {
            for (id, n) in [("a", a), ("b", b), ("c", c), ("d", d)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let q = a * c;
            let l = a * d + b * c;
            let k = b * d;
            push(
                &mut nodes,
                "quadratic",
                "multiply_x_terms",
                &["a", "c"],
                V::Integer(q),
                &format!("Multiply the x-terms: ({a}x)({c}x) = {q}x^2."),
            );
            push(
                &mut nodes,
                "linear",
                "combine_cross_terms",
                &["a", "b", "c", "d"],
                V::Integer(l),
                &format!("Add the cross terms: ({a}x)({d}) + ({b})({c}x) = {l}x."),
            );
            push(
                &mut nodes,
                "constant",
                "multiply_constants",
                &["b", "d"],
                V::Integer(k),
                &format!("Multiply the constants: {b} × {d} = {k}."),
            );
            let answer = V::Polynomial([q, l, k]);
            push(
                &mut nodes,
                "polynomial",
                "assemble_polynomial",
                &["quadratic", "linear", "constant"],
                answer.clone(),
                "Collect the three coefficients in descending powers of x.",
            );
            finish(
                format!(
                    "Expand ({})({}) and report the polynomial in descending powers of x.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "x", *d)
                ),
                answer,
                nodes,
                "polynomial",
            )
        }
        Task::SolveLinearEquation { a, b, c, d } => {
            for (id, n) in [("a", a), ("b", b), ("c", c), ("d", d)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let coefficient = a - c;
            let constant = d - b;
            let answer = fraction(constant as i128, coefficient as i128);
            push(
                &mut nodes,
                "coefficient",
                "collect_x_terms",
                &["a", "c"],
                V::Integer(coefficient),
                &format!("Move the x-terms together: ({a} - {c})x = {coefficient}x."),
            );
            push(
                &mut nodes,
                "constant",
                "move_constants",
                &["b", "d"],
                V::Integer(constant),
                &format!("Move constants to the other side: {d} - ({b}) = {constant}."),
            );
            push(
                &mut nodes,
                "solution",
                "divide_by_coefficient",
                &["coefficient", "constant"],
                answer.clone(),
                &format!(
                    "Divide by {coefficient}: x = {constant}/{coefficient} = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!(
                    "Solve the equation {} = {} for x.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "x", *d)
                ),
                answer,
                nodes,
                "solution",
            )
        }
        Task::EvaluateQuadratic { a, b, c, x } => {
            for (id, n) in [("a", a), ("b", b), ("c", c), ("x", x)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let square = x * x;
            let quad = a * square;
            let linear = b * x;
            let answer = V::Integer(quad + linear + c);
            push(
                &mut nodes,
                "square",
                "square_input",
                &["x"],
                V::Integer(square),
                &format!("First compute x^2: ({x})^2 = {square}."),
            );
            push(
                &mut nodes,
                "quadratic_term",
                "scale_square",
                &["a", "square"],
                V::Integer(quad),
                &format!("The quadratic term is {a} × {square} = {quad}."),
            );
            push(
                &mut nodes,
                "linear_term",
                "scale_input",
                &["b", "x"],
                V::Integer(linear),
                &format!("The linear term is {b} × {x} = {linear}."),
            );
            push(
                &mut nodes,
                "value",
                "sum_polynomial_terms",
                &["quadratic_term", "linear_term", "c"],
                answer.clone(),
                &format!(
                    "Add the terms: {quad} + ({linear}) + ({c}) = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!("Evaluate {} at x = {x}.", format_polynomial([*a, *b, *c])),
                answer,
                nodes,
                "value",
            )
        }
        Task::AbsoluteEquation { center, distance } => {
            add_leaf(&mut nodes, "center", V::Integer(*center));
            add_leaf(&mut nodes, "distance", V::Integer(*distance));
            let lo = center - distance;
            let hi = center + distance;
            push(
                &mut nodes,
                "left_case",
                "absolute_left_case",
                &["center", "distance"],
                V::Integer(lo),
                &format!("For x ≤ {center}, solve {center} - x = {distance}, giving x = {lo}."),
            );
            push(
                &mut nodes,
                "right_case",
                "absolute_right_case",
                &["center", "distance"],
                V::Integer(hi),
                &format!("For x ≥ {center}, solve x - ({center}) = {distance}, giving x = {hi}."),
            );
            let answer = V::IntegerSet(vec![lo, hi]);
            push(
                &mut nodes,
                "solutions",
                "combine_case_solutions",
                &["left_case", "right_case"],
                answer.clone(),
                &format!(
                    "Both case solutions satisfy the original equation, so the solution set is {{{lo}, {hi}}}."
                ),
            );
            finish(
                format!("Solve |x - ({center})| = {distance} over the integers. Show both cases."),
                answer,
                nodes,
                "solutions",
            )
        }
        Task::RestrictedCancellation { excluded, rhs } => {
            add_leaf(&mut nodes, "excluded", V::Integer(*excluded));
            add_leaf(&mut nodes, "rhs", V::Integer(*rhs));
            let candidate = rhs - excluded;
            let answer_set = if candidate == *excluded {
                vec![]
            } else {
                vec![candidate]
            };
            push(
                &mut nodes,
                "reduced",
                "cancel_common_factor_with_domain",
                &["excluded", "rhs"],
                V::Integer(candidate),
                &format!(
                    "For x ≠ {excluded}, cancel x - ({excluded}) to obtain x + ({excluded}) = {rhs}, so the only candidate is x = {rhs} - ({excluded}) = {candidate}."
                ),
            );
            let answer = V::IntegerSet(answer_set.clone());
            let work = if answer_set.is_empty() {
                format!(
                    "The candidate x = {candidate} is excluded by the original denominator x - ({excluded}); therefore there is no solution."
                )
            } else {
                format!(
                    "Since {candidate} ≠ {excluded}, it is in the original domain; the solution set is {{{candidate}}}."
                )
            };
            push(
                &mut nodes,
                "domain_checked",
                "reject_excluded_value",
                &["reduced", "excluded"],
                answer.clone(),
                &work,
            );
            finish(
                format!(
                    "Solve (x^2 - ({excluded})^2)/(x - ({excluded})) = {rhs}, with the explicit restriction x ≠ {excluded}."
                ),
                answer,
                nodes,
                "domain_checked",
            )
        }
        Task::PiecewiseEvaluation {
            threshold,
            x,
            low_slope,
            low_intercept,
            high_slope,
            high_intercept,
        } => {
            for (id, n) in [("threshold", threshold), ("x", x)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let (slope, intercept, branch, rule) = if x <= threshold {
                add_leaf(&mut nodes, "low_slope", V::Integer(*low_slope));
                add_leaf(&mut nodes, "low_intercept", V::Integer(*low_intercept));
                (*low_slope, *low_intercept, 1, "x ≤ threshold")
            } else {
                add_leaf(&mut nodes, "high_slope", V::Integer(*high_slope));
                add_leaf(&mut nodes, "high_intercept", V::Integer(*high_intercept));
                (*high_slope, *high_intercept, 2, "x > threshold")
            };
            push(
                &mut nodes,
                "branch",
                "select_piecewise_branch",
                &["threshold", "x"],
                V::Integer(branch),
                &format!(
                    "Because x = {x} is {}, use the {} branch.",
                    if x <= threshold {
                        "at or below"
                    } else {
                        "above"
                    },
                    rule
                ),
            );
            let answer = V::Integer(slope * x + intercept);
            push(
                &mut nodes,
                "value",
                "evaluate_selected_branch",
                &[
                    "branch",
                    if branch == 1 {
                        "low_slope"
                    } else {
                        "high_slope"
                    },
                    if branch == 1 {
                        "low_intercept"
                    } else {
                        "high_intercept"
                    },
                    "x",
                ],
                answer.clone(),
                &format!(
                    "Substitute into the selected branch: {slope}({x}) + ({intercept}) = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!(
                    "Let f(t) = {} when t ≤ {threshold}, and f(t) = {} when t > {threshold}. Find f({x}).",
                    format_linear(*low_slope, "t", *low_intercept),
                    format_linear(*high_slope, "t", *high_intercept)
                ),
                answer,
                nodes,
                "value",
            )
        }
        Task::DiscountThenTax {
            price_cents,
            discount_basis_points,
            tax_basis_points,
        } => {
            add_leaf(&mut nodes, "price", V::MoneyCents(*price_cents));
            add_leaf(
                &mut nodes,
                "discount_rate",
                V::Integer(*discount_basis_points),
            );
            let discount = price_cents * discount_basis_points / 10_000;
            let after_discount = price_cents - discount;
            add_leaf(&mut nodes, "tax_rate", V::Integer(*tax_basis_points));
            let tax = after_discount * tax_basis_points / 10_000;
            let answer = V::MoneyCents(after_discount + tax);
            push(
                &mut nodes,
                "discount_amount",
                "apply_discount_basis_points",
                &["price", "discount_rate"],
                V::MoneyCents(discount),
                &format!(
                    "A {}% discount on {} is {}.",
                    display_scaled(*discount_basis_points * 10, 3),
                    money(*price_cents),
                    money(discount)
                ),
            );
            push(
                &mut nodes,
                "discounted_price",
                "subtract_discount",
                &["price", "discount_amount"],
                V::MoneyCents(after_discount),
                &format!(
                    "Subtract the discount: {} - {} = {}.",
                    money(*price_cents),
                    money(discount),
                    money(after_discount)
                ),
            );
            push(
                &mut nodes,
                "tax_amount",
                "apply_tax_after_discount",
                &["discounted_price", "tax_rate"],
                V::MoneyCents(tax),
                &format!(
                    "Tax the reduced price at {}%: {} × {} = {}.",
                    display_scaled(*tax_basis_points * 10, 3),
                    money(after_discount),
                    display_scaled(*tax_basis_points, 4),
                    money(tax)
                ),
            );
            push(
                &mut nodes,
                "final_price",
                "add_tax",
                &["discounted_price", "tax_amount"],
                answer.clone(),
                &format!(
                    "Add the tax to the discounted price: {} + {} = {}.",
                    money(after_discount),
                    money(tax),
                    money(after_discount + tax)
                ),
            );
            finish(
                format!(
                    "A {} item receives a {}% discount, then {}% sales tax is applied to the discounted price. Find the final price.",
                    money(*price_cents),
                    display_scaled(*discount_basis_points * 10, 3),
                    display_scaled(*tax_basis_points * 10, 3)
                ),
                answer,
                nodes,
                "final_price",
            )
        }
        Task::RecipeScale {
            base_servings,
            target_servings,
            ingredient_milliliters,
        } => {
            add_leaf(&mut nodes, "base_servings", V::Integer(*base_servings));
            add_leaf(&mut nodes, "target_servings", V::Integer(*target_servings));
            add_leaf(
                &mut nodes,
                "base_amount",
                V::Integer(*ingredient_milliliters),
            );
            let factor = fraction(*target_servings as i128, *base_servings as i128);
            let scaled = ingredient_milliliters * target_servings / base_servings;
            let answer = V::Integer(scaled);
            push(
                &mut nodes,
                "scale_factor",
                "target_over_base_servings",
                &["target_servings", "base_servings"],
                factor.clone(),
                &format!(
                    "The scale factor is target servings divided by base servings: {target_servings}/{base_servings} = {}.",
                    display_answer(&factor)
                ),
            );
            push(
                &mut nodes,
                "scaled_amount",
                "scale_ingredient_quantity",
                &["base_amount", "scale_factor"],
                answer.clone(),
                &format!(
                    "Multiply the original quantity by the scale factor: {ingredient_milliliters} × {} = {scaled} mL.",
                    display_answer(&factor)
                ),
            );
            finish(
                format!(
                    "A recipe for {base_servings} servings uses {ingredient_milliliters} mL of an ingredient. How many milliliters are needed for {target_servings} servings?"
                ),
                answer,
                nodes,
                "scaled_amount",
            )
        }
        Task::TwoLegTravelTime {
            distance1_km,
            speed1_kph,
            distance2_km,
            speed2_kph,
        } => {
            for (id, n) in [
                ("distance1", distance1_km),
                ("speed1", speed1_kph),
                ("distance2", distance2_km),
                ("speed2", speed2_kph),
            ] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let t1 = fraction(*distance1_km as i128, *speed1_kph as i128);
            let t2 = fraction(*distance2_km as i128, *speed2_kph as i128);
            let (n1, d1) = rat_parts(&t1);
            let (n2, d2) = rat_parts(&t2);
            let total = fraction((n1 * d2 + n2 * d1) as i128, (d1 * d2) as i128);
            let (tn, td) = rat_parts(&total);
            let minutes = tn * 60 / td;
            let answer = V::Integer(minutes);
            push(
                &mut nodes,
                "time1_hours",
                "distance_over_speed_leg_1",
                &["distance1", "speed1"],
                t1.clone(),
                &format!(
                    "Leg 1 takes {distance1_km}/{speed1_kph} = {} hours.",
                    display_answer(&t1)
                ),
            );
            push(
                &mut nodes,
                "time2_hours",
                "distance_over_speed_leg_2",
                &["distance2", "speed2"],
                t2.clone(),
                &format!(
                    "Leg 2 takes {distance2_km}/{speed2_kph} = {} hours.",
                    display_answer(&t2)
                ),
            );
            push(
                &mut nodes,
                "total_hours",
                "add_leg_times",
                &["time1_hours", "time2_hours"],
                total.clone(),
                &format!(
                    "Total travel time is {} + {} = {} hours.",
                    display_answer(&t1),
                    display_answer(&t2),
                    display_answer(&total)
                ),
            );
            push(
                &mut nodes,
                "total_minutes",
                "convert_hours_to_minutes",
                &["total_hours"],
                answer.clone(),
                &format!(
                    "Convert hours to minutes: {} × 60 = {minutes} minutes.",
                    display_answer(&total)
                ),
            );
            finish(
                format!(
                    "A trip has two legs: {distance1_km} km at {speed1_kph} km/h, then {distance2_km} km at {speed2_kph} km/h. Find the total travel time in minutes."
                ),
                answer,
                nodes,
                "total_minutes",
            )
        }
        Task::MatrixVector { matrix, vector } => {
            add_leaf(&mut nodes, "matrix", V::Matrix(*matrix));
            add_leaf(&mut nodes, "vector", V::Vector(*vector));
            let r0 = matrix[0][0] * vector[0] + matrix[0][1] * vector[1];
            let r1 = matrix[1][0] * vector[0] + matrix[1][1] * vector[1];
            push(
                &mut nodes,
                "row0",
                "matrix_row_dot_vector",
                &["matrix", "vector"],
                V::Integer(r0),
                &format!(
                    "First row: {} × {} + {} × {} = {r0}.",
                    matrix[0][0], vector[0], matrix[0][1], vector[1]
                ),
            );
            push(
                &mut nodes,
                "row1",
                "matrix_row_dot_vector",
                &["matrix", "vector"],
                V::Integer(r1),
                &format!(
                    "Second row: {} × {} + {} × {} = {r1}.",
                    matrix[1][0], vector[0], matrix[1][1], vector[1]
                ),
            );
            let answer = V::Vector([r0, r1]);
            push(
                &mut nodes,
                "product",
                "assemble_vector",
                &["row0", "row1"],
                answer.clone(),
                "Place the two row products in order to form the output vector.",
            );
            finish(
                format!(
                    "Compute [[{}, {}], [{}, {}]] × ( {}, {} ).",
                    matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1], vector[0], vector[1]
                ),
                answer,
                nodes,
                "product",
            )
        }
        Task::Determinant2x2 { matrix } => {
            add_leaf(&mut nodes, "matrix", V::Matrix(*matrix));
            let ad = matrix[0][0] * matrix[1][1];
            let bc = matrix[0][1] * matrix[1][0];
            let answer = V::Integer(ad - bc);
            push(
                &mut nodes,
                "diagonal_ad",
                "multiply_main_diagonal",
                &["matrix"],
                V::Integer(ad),
                &format!(
                    "Multiply the main diagonal: {} × {} = {ad}.",
                    matrix[0][0], matrix[1][1]
                ),
            );
            push(
                &mut nodes,
                "diagonal_bc",
                "multiply_other_diagonal",
                &["matrix"],
                V::Integer(bc),
                &format!(
                    "Multiply the other diagonal: {} × {} = {bc}.",
                    matrix[0][1], matrix[1][0]
                ),
            );
            push(
                &mut nodes,
                "determinant",
                "subtract_diagonal_products",
                &["diagonal_ad", "diagonal_bc"],
                answer.clone(),
                &format!(
                    "The determinant is {ad} - ({bc}) = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!(
                    "Find the determinant of [[{}, {}], [{}, {}]].",
                    matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
                ),
                answer,
                nodes,
                "determinant",
            )
        }
        Task::SolveLinearSystem2x2 { matrix, rhs } => {
            add_leaf(&mut nodes, "matrix", V::Matrix(*matrix));
            add_leaf(&mut nodes, "rhs", V::Vector(*rhs));
            let det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
            let dx = rhs[0] * matrix[1][1] - matrix[0][1] * rhs[1];
            let dy = matrix[0][0] * rhs[1] - rhs[0] * matrix[1][0];
            let x = dx / det;
            let y = dy / det;
            let answer = V::IntegerPair(x, y);
            push(
                &mut nodes,
                "det",
                "system_coefficient_determinant",
                &["matrix"],
                V::Integer(det),
                &format!(
                    "The coefficient determinant is {} × {} - {} × {} = {det}.",
                    matrix[0][0], matrix[1][1], matrix[0][1], matrix[1][0]
                ),
            );
            push(
                &mut nodes,
                "det_x",
                "cramer_numerator_x",
                &["matrix", "rhs"],
                V::Integer(dx),
                &format!("Replace the first column by the right side: D_x = {dx}."),
            );
            push(
                &mut nodes,
                "det_y",
                "cramer_numerator_y",
                &["matrix", "rhs"],
                V::Integer(dy),
                &format!("Replace the second column by the right side: D_y = {dy}."),
            );
            push(
                &mut nodes,
                "solution",
                "cramer_rule",
                &["det", "det_x", "det_y"],
                answer.clone(),
                &format!("Cramer's rule gives x = {dx}/{det} = {x} and y = {dy}/{det} = {y}."),
            );
            finish(
                format!(
                    "Solve the system ({})x + ({})y = {} and ({})x + ({})y = {}.",
                    matrix[0][0], matrix[0][1], rhs[0], matrix[1][0], matrix[1][1], rhs[1]
                ),
                answer,
                nodes,
                "solution",
            )
        }
        Task::ComposeAffineEvaluation { a, b, c, d, x } => {
            for (id, n) in [("a", a), ("b", b), ("c", c), ("d", d), ("x", x)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let inner = a * x + b;
            let answer = V::Integer(c * inner + d);
            push(
                &mut nodes,
                "inner_value",
                "evaluate_inner_affine",
                &["a", "b", "x"],
                V::Integer(inner),
                &format!("Evaluate f(x) = {a}x {b:+} at x = {x}: f({x}) = {inner}."),
            );
            push(
                &mut nodes,
                "outer_value",
                "evaluate_outer_affine",
                &["c", "d", "inner_value"],
                answer.clone(),
                &format!(
                    "Use the inner result as the input to g(u) = {c}u {d:+}: g({inner}) = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!(
                    "Let f(x) = {} and g(u) = {}. Evaluate g(f({x})).",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "u", *d)
                ),
                answer,
                nodes,
                "outer_value",
            )
        }
        Task::SolveComposedAffine { a, b, c, d, target } => {
            for (id, n) in [("a", a), ("b", b), ("c", c), ("d", d), ("target", target)] {
                add_leaf(&mut nodes, id, V::Integer(*n));
            }
            let coefficient = c * a;
            let constant = c * b + d;
            let rhs = target - constant;
            let answer = fraction(rhs as i128, coefficient as i128);
            push(
                &mut nodes,
                "composed_coefficient",
                "compose_affine_coefficients",
                &["a", "c"],
                V::Integer(coefficient),
                &format!("The coefficient of x in g(f(x)) is {c} × {a} = {coefficient}."),
            );
            push(
                &mut nodes,
                "composed_constant",
                "compose_affine_constants",
                &["b", "c", "d"],
                V::Integer(constant),
                &format!("The constant in g(f(x)) is {c} × {b} + ({d}) = {constant}."),
            );
            push(
                &mut nodes,
                "target_difference",
                "move_composed_constant",
                &["target", "composed_constant"],
                V::Integer(rhs),
                &format!(
                    "Subtract the composed constant from the target: {target} - ({constant}) = {rhs}."
                ),
            );
            push(
                &mut nodes,
                "solution",
                "solve_composed_affine_equation",
                &["composed_coefficient", "target_difference"],
                answer.clone(),
                &format!(
                    "Solve {coefficient}x = {rhs}, giving x = {}.",
                    display_answer(&answer)
                ),
            );
            finish(
                format!(
                    "For f(x) = {} and g(u) = {}, solve g(f(x)) = {target}.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "u", *d)
                ),
                answer,
                nodes,
                "solution",
            )
        }
        Task::ComposeMatricesOnVector {
            outer,
            inner,
            vector,
        } => {
            add_leaf(&mut nodes, "outer", V::Matrix(*outer));
            add_leaf(&mut nodes, "inner", V::Matrix(*inner));
            add_leaf(&mut nodes, "vector", V::Vector(*vector));
            let mid0 = inner[0][0] * vector[0] + inner[0][1] * vector[1];
            let mid1 = inner[1][0] * vector[0] + inner[1][1] * vector[1];
            push(
                &mut nodes,
                "inner_result",
                "apply_inner_matrix",
                &["inner", "vector"],
                V::Vector([mid0, mid1]),
                &format!(
                    "Apply the inner matrix first: it sends ({}, {}) to ({mid0}, {mid1}).",
                    vector[0], vector[1]
                ),
            );
            let out0 = outer[0][0] * mid0 + outer[0][1] * mid1;
            let out1 = outer[1][0] * mid0 + outer[1][1] * mid1;
            let answer = V::Vector([out0, out1]);
            push(
                &mut nodes,
                "outer_result",
                "apply_outer_matrix",
                &["outer", "inner_result"],
                answer.clone(),
                &format!("Now apply the outer matrix: row products give ({out0}, {out1})."),
            );
            finish(
                format!(
                    "Apply [[{}, {}], [{}, {}]] to the result of applying [[{}, {}], [{}, {}]] to ( {}, {} ), in that order.",
                    outer[0][0],
                    outer[0][1],
                    outer[1][0],
                    outer[1][1],
                    inner[0][0],
                    inner[0][1],
                    inner[1][0],
                    inner[1][1],
                    vector[0],
                    vector[1]
                ),
                answer,
                nodes,
                "outer_result",
            )
        }
    }
}

fn rat_parts(value: &V) -> (i64, i64) {
    match value {
        V::Rational {
            numerator,
            denominator,
        } => (*numerator, *denominator),
        _ => unreachable!(),
    }
}
