use std::collections::{BTreeMap, BTreeSet};

use crate::model::{
    BuiltDerivation, ExactValue as V, GraphNode, MAX_CANDIDATES, MAX_GRAPH_NODES, MAX_TEXT_BYTES,
    MetadataRow, ProofGraph, STATUS, Task, TextRow, format_linear, format_polynomial, leaf, node,
    normalized_prompt, render_text, sha256,
};

fn push(nodes: &mut Vec<GraphNode>, id: &str, op: &str, deps: &[&str], value: V) {
    nodes.push(node(id, op, deps, value, None));
}
fn input(nodes: &mut Vec<GraphNode>, id: &str, value: V) {
    nodes.push(leaf(id, value));
}
fn gcd(mut x: i128, mut y: i128) -> i128 {
    x = x.abs();
    y = y.abs();
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    x.max(1)
}
fn rational(n: i128, d: i128) -> V {
    assert_ne!(d, 0);
    let sign = if d < 0 { -1 } else { 1 };
    let common = gcd(n, d);
    V::Rational {
        numerator: (n / common * sign) as i64,
        denominator: (d.abs() / common) as i64,
    }
}
fn parts(value: &V) -> (i128, i128) {
    match value {
        V::Rational {
            numerator,
            denominator,
        } => (*numerator as i128, *denominator as i128),
        _ => unreachable!(),
    }
}
fn exact_div(n: i128, d: i128) -> i64 {
    assert_ne!(d, 0);
    assert_eq!(n % d, 0, "fixture expects an integral exact result");
    (n / d) as i64
}

fn expected(task: &Task) -> BuiltDerivation {
    let mut nodes = Vec::new();
    let (question, answer, answer_node) = match task {
        Task::FractionAdd {
            a_num,
            a_den,
            b_num,
            b_den,
        } => {
            input(&mut nodes, "a", rational(*a_num as i128, *a_den as i128));
            input(&mut nodes, "b", rational(*b_num as i128, *b_den as i128));
            let (left_n, left_d) = (*a_num as i128, *a_den as i128);
            let (right_n, right_d) = (*b_num as i128, *b_den as i128);
            let result = rational(left_n * right_d + right_n * left_d, left_d * right_d);
            push(
                &mut nodes,
                "sum",
                "rational_add_reduce",
                &["a", "b"],
                result.clone(),
            );
            (
                format!(
                    "Add the exact fractions {} and {}. Give the result in lowest terms.",
                    fmt_fraction(*a_num, *a_den),
                    fmt_fraction(*b_num, *b_den)
                ),
                result,
                "sum",
            )
        }
        Task::FractionMultiply {
            a_num,
            a_den,
            b_num,
            b_den,
        } => {
            input(&mut nodes, "a", rational(*a_num as i128, *a_den as i128));
            input(&mut nodes, "b", rational(*b_num as i128, *b_den as i128));
            let cross1 = gcd(*a_num as i128, *b_den as i128);
            let cross2 = gcd(*b_num as i128, *a_den as i128);
            let result = rational(
                (*a_num as i128 / cross1) * (*b_num as i128 / cross2),
                (*a_den as i128 / cross2) * (*b_den as i128 / cross1),
            );
            push(
                &mut nodes,
                "product",
                "rational_multiply_reduce",
                &["a", "b"],
                result.clone(),
            );
            (
                format!(
                    "Multiply {} by {} and give the result in lowest terms.",
                    fmt_fraction(*a_num, *a_den),
                    fmt_fraction(*b_num, *b_den)
                ),
                result,
                "product",
            )
        }
        Task::DecimalAdd {
            left_milli,
            right_milli,
        } => {
            input(&mut nodes, "left", V::DecimalMilli(*left_milli));
            input(&mut nodes, "right", V::DecimalMilli(*right_milli));
            let sum = (*left_milli as i128 + *right_milli as i128) as i64;
            let result = V::DecimalMilli(sum);
            push(
                &mut nodes,
                "sum",
                "decimal_milli_add",
                &["left", "right"],
                result.clone(),
            );
            (
                format!(
                    "Add {} and {} exactly. Write the answer as a decimal with three places.",
                    fixed(*left_milli, 3),
                    fixed(*right_milli, 3)
                ),
                result,
                "sum",
            )
        }
        Task::PercentOfMoney {
            amount_cents,
            percent_basis_points,
        } => {
            input(&mut nodes, "amount", V::MoneyCents(*amount_cents));
            input(&mut nodes, "rate", V::Integer(*percent_basis_points));
            let numerator = *amount_cents as i128 * *percent_basis_points as i128;
            let cents = exact_div(numerator, 10_000);
            let result = V::MoneyCents(cents);
            push(
                &mut nodes,
                "percentage",
                "money_times_basis_points",
                &["amount", "rate"],
                result.clone(),
            );
            (
                format!(
                    "Find {}% of {}. Give the exact amount in dollars and cents.",
                    fixed(*percent_basis_points * 10, 3),
                    dollars(*amount_cents)
                ),
                result,
                "percentage",
            )
        }
        Task::ExpandBinomials { a, b, c, d } => {
            for (id, value) in [("a", a), ("b", b), ("c", c), ("d", d)] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let q = *a * *c;
            let linear_terms = [*a * *d, *b * *c];
            let l = linear_terms[0] + linear_terms[1];
            let k = *b * *d;
            push(
                &mut nodes,
                "quadratic",
                "multiply_x_terms",
                &["a", "c"],
                V::Integer(q),
            );
            push(
                &mut nodes,
                "linear",
                "combine_cross_terms",
                &["a", "b", "c", "d"],
                V::Integer(l),
            );
            push(
                &mut nodes,
                "constant",
                "multiply_constants",
                &["b", "d"],
                V::Integer(k),
            );
            let result = V::Polynomial([q, l, k]);
            push(
                &mut nodes,
                "polynomial",
                "assemble_polynomial",
                &["quadratic", "linear", "constant"],
                result.clone(),
            );
            (
                format!(
                    "Expand ({})({}) and report the polynomial in descending powers of x.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "x", *d)
                ),
                result,
                "polynomial",
            )
        }
        Task::SolveLinearEquation { a, b, c, d } => {
            for (id, value) in [("a", a), ("b", b), ("c", c), ("d", d)] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let coefficient = *a as i128 - *c as i128;
            let constant = *d as i128 - *b as i128;
            let solution = rational(constant, coefficient);
            push(
                &mut nodes,
                "coefficient",
                "collect_x_terms",
                &["a", "c"],
                V::Integer(coefficient as i64),
            );
            push(
                &mut nodes,
                "constant",
                "move_constants",
                &["b", "d"],
                V::Integer(constant as i64),
            );
            push(
                &mut nodes,
                "solution",
                "divide_by_coefficient",
                &["coefficient", "constant"],
                solution.clone(),
            );
            (
                format!(
                    "Solve the equation {} = {} for x.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "x", *d)
                ),
                solution,
                "solution",
            )
        }
        Task::EvaluateQuadratic { a, b, c, x } => {
            for (id, value) in [("a", a), ("b", b), ("c", c), ("x", x)] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let square = (*x as i128) * (*x as i128);
            let quad = (*a as i128) * square;
            let linear = (*b as i128) * (*x as i128);
            let total = ((quad + linear) + *c as i128) as i64;
            push(
                &mut nodes,
                "square",
                "square_input",
                &["x"],
                V::Integer(square as i64),
            );
            push(
                &mut nodes,
                "quadratic_term",
                "scale_square",
                &["a", "square"],
                V::Integer(quad as i64),
            );
            push(
                &mut nodes,
                "linear_term",
                "scale_input",
                &["b", "x"],
                V::Integer(linear as i64),
            );
            let result = V::Integer(total);
            push(
                &mut nodes,
                "value",
                "sum_polynomial_terms",
                &["quadratic_term", "linear_term", "c"],
                result.clone(),
            );
            (
                format!("Evaluate {} at x = {x}.", format_polynomial([*a, *b, *c])),
                result,
                "value",
            )
        }
        Task::AbsoluteEquation { center, distance } => {
            input(&mut nodes, "center", V::Integer(*center));
            input(&mut nodes, "distance", V::Integer(*distance));
            let candidates = [*center - *distance, *center + *distance];
            let mut valid = candidates
                .into_iter()
                .filter(|candidate| (candidate - center).abs() == *distance)
                .collect::<Vec<_>>();
            valid.sort_unstable();
            push(
                &mut nodes,
                "left_case",
                "absolute_left_case",
                &["center", "distance"],
                V::Integer(*center - *distance),
            );
            push(
                &mut nodes,
                "right_case",
                "absolute_right_case",
                &["center", "distance"],
                V::Integer(*center + *distance),
            );
            let result = V::IntegerSet(valid);
            push(
                &mut nodes,
                "solutions",
                "combine_case_solutions",
                &["left_case", "right_case"],
                result.clone(),
            );
            (
                format!("Solve |x - ({center})| = {distance} over the integers. Show both cases."),
                result,
                "solutions",
            )
        }
        Task::RestrictedCancellation { excluded, rhs } => {
            input(&mut nodes, "excluded", V::Integer(*excluded));
            input(&mut nodes, "rhs", V::Integer(*rhs));
            let candidate = *rhs - *excluded;
            push(
                &mut nodes,
                "reduced",
                "cancel_common_factor_with_domain",
                &["excluded", "rhs"],
                V::Integer(candidate),
            );
            let result = if candidate != *excluded && candidate + *excluded == *rhs {
                V::IntegerSet(vec![candidate])
            } else {
                V::IntegerSet(vec![])
            };
            push(
                &mut nodes,
                "domain_checked",
                "reject_excluded_value",
                &["reduced", "excluded"],
                result.clone(),
            );
            (
                format!(
                    "Solve (x^2 - ({excluded})^2)/(x - ({excluded})) = {rhs}, with the explicit restriction x ≠ {excluded}."
                ),
                result,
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
            input(&mut nodes, "threshold", V::Integer(*threshold));
            input(&mut nodes, "x", V::Integer(*x));
            let (slope, intercept, branch, rule) = if x <= threshold {
                input(&mut nodes, "low_slope", V::Integer(*low_slope));
                input(&mut nodes, "low_intercept", V::Integer(*low_intercept));
                (*low_slope, *low_intercept, 1, "x ≤ threshold")
            } else {
                input(&mut nodes, "high_slope", V::Integer(*high_slope));
                input(&mut nodes, "high_intercept", V::Integer(*high_intercept));
                (*high_slope, *high_intercept, 2, "x > threshold")
            };
            push(
                &mut nodes,
                "branch",
                "select_piecewise_branch",
                &["threshold", "x"],
                V::Integer(branch),
            );
            let result = V::Integer(slope * *x + intercept);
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
                result.clone(),
            );
            let _ = rule;
            (
                format!(
                    "Let f(t) = {} when t ≤ {threshold}, and f(t) = {} when t > {threshold}. Find f({x}).",
                    format_linear(*low_slope, "t", *low_intercept),
                    format_linear(*high_slope, "t", *high_intercept)
                ),
                result,
                "value",
            )
        }
        Task::DiscountThenTax {
            price_cents,
            discount_basis_points,
            tax_basis_points,
        } => {
            input(&mut nodes, "price", V::MoneyCents(*price_cents));
            input(
                &mut nodes,
                "discount_rate",
                V::Integer(*discount_basis_points),
            );
            input(&mut nodes, "tax_rate", V::Integer(*tax_basis_points));
            let discounted = exact_div(
                *price_cents as i128 * (10_000 - *discount_basis_points as i128),
                10_000,
            );
            let discount = *price_cents - discounted;
            let final_price = exact_div(
                discounted as i128 * (10_000 + *tax_basis_points as i128),
                10_000,
            );
            let tax = final_price - discounted;
            push(
                &mut nodes,
                "discount_amount",
                "apply_discount_basis_points",
                &["price", "discount_rate"],
                V::MoneyCents(discount),
            );
            push(
                &mut nodes,
                "discounted_price",
                "subtract_discount",
                &["price", "discount_amount"],
                V::MoneyCents(discounted),
            );
            push(
                &mut nodes,
                "tax_amount",
                "apply_tax_after_discount",
                &["discounted_price", "tax_rate"],
                V::MoneyCents(tax),
            );
            let result = V::MoneyCents(final_price);
            push(
                &mut nodes,
                "final_price",
                "add_tax",
                &["discounted_price", "tax_amount"],
                result.clone(),
            );
            (
                format!(
                    "A {} item receives a {}% discount, then {}% sales tax is applied to the discounted price. Find the final price.",
                    dollars(*price_cents),
                    fixed(*discount_basis_points * 10, 3),
                    fixed(*tax_basis_points * 10, 3)
                ),
                result,
                "final_price",
            )
        }
        Task::RecipeScale {
            base_servings,
            target_servings,
            ingredient_milliliters,
        } => {
            input(&mut nodes, "base_servings", V::Integer(*base_servings));
            input(&mut nodes, "target_servings", V::Integer(*target_servings));
            input(
                &mut nodes,
                "base_amount",
                V::Integer(*ingredient_milliliters),
            );
            let factor = rational(*target_servings as i128, *base_servings as i128);
            let amount = exact_div(
                *ingredient_milliliters as i128 * *target_servings as i128,
                *base_servings as i128,
            );
            push(
                &mut nodes,
                "scale_factor",
                "target_over_base_servings",
                &["target_servings", "base_servings"],
                factor,
            );
            let result = V::Integer(amount);
            push(
                &mut nodes,
                "scaled_amount",
                "scale_ingredient_quantity",
                &["base_amount", "scale_factor"],
                result.clone(),
            );
            (
                format!(
                    "A recipe for {base_servings} servings uses {ingredient_milliliters} mL of an ingredient. How many milliliters are needed for {target_servings} servings?"
                ),
                result,
                "scaled_amount",
            )
        }
        Task::TwoLegTravelTime {
            distance1_km,
            speed1_kph,
            distance2_km,
            speed2_kph,
        } => {
            for (id, value) in [
                ("distance1", distance1_km),
                ("speed1", speed1_kph),
                ("distance2", distance2_km),
                ("speed2", speed2_kph),
            ] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let t1 = rational(*distance1_km as i128, *speed1_kph as i128);
            let t2 = rational(*distance2_km as i128, *speed2_kph as i128);
            let (n1, d1) = parts(&t1);
            let (n2, d2) = parts(&t2);
            let total = rational(n1 * d2 + n2 * d1, d1 * d2);
            let (tn, td) = parts(&total);
            let minutes = exact_div(tn * 60, td);
            push(
                &mut nodes,
                "time1_hours",
                "distance_over_speed_leg_1",
                &["distance1", "speed1"],
                t1,
            );
            push(
                &mut nodes,
                "time2_hours",
                "distance_over_speed_leg_2",
                &["distance2", "speed2"],
                t2,
            );
            push(
                &mut nodes,
                "total_hours",
                "add_leg_times",
                &["time1_hours", "time2_hours"],
                total,
            );
            let result = V::Integer(minutes);
            push(
                &mut nodes,
                "total_minutes",
                "convert_hours_to_minutes",
                &["total_hours"],
                result.clone(),
            );
            (
                format!(
                    "A trip has two legs: {distance1_km} km at {speed1_kph} km/h, then {distance2_km} km at {speed2_kph} km/h. Find the total travel time in minutes."
                ),
                result,
                "total_minutes",
            )
        }
        Task::MatrixVector { matrix, vector } => {
            input(&mut nodes, "matrix", V::Matrix(*matrix));
            input(&mut nodes, "vector", V::Vector(*vector));
            let products = [
                (matrix[0][0] as i128 * vector[0] as i128)
                    + (matrix[0][1] as i128 * vector[1] as i128),
                (matrix[1][0] as i128 * vector[0] as i128)
                    + (matrix[1][1] as i128 * vector[1] as i128),
            ];
            push(
                &mut nodes,
                "row0",
                "matrix_row_dot_vector",
                &["matrix", "vector"],
                V::Integer(products[0] as i64),
            );
            push(
                &mut nodes,
                "row1",
                "matrix_row_dot_vector",
                &["matrix", "vector"],
                V::Integer(products[1] as i64),
            );
            let result = V::Vector([products[0] as i64, products[1] as i64]);
            push(
                &mut nodes,
                "product",
                "assemble_vector",
                &["row0", "row1"],
                result.clone(),
            );
            (
                format!(
                    "Compute [[{}, {}], [{}, {}]] × ( {}, {} ).",
                    matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1], vector[0], vector[1]
                ),
                result,
                "product",
            )
        }
        Task::Determinant2x2 { matrix } => {
            input(&mut nodes, "matrix", V::Matrix(*matrix));
            let main_diagonal = matrix[0][0] as i128 * matrix[1][1] as i128;
            let other_diagonal = matrix[0][1] as i128 * matrix[1][0] as i128;
            push(
                &mut nodes,
                "diagonal_ad",
                "multiply_main_diagonal",
                &["matrix"],
                V::Integer(main_diagonal as i64),
            );
            push(
                &mut nodes,
                "diagonal_bc",
                "multiply_other_diagonal",
                &["matrix"],
                V::Integer(other_diagonal as i64),
            );
            let result = V::Integer((main_diagonal - other_diagonal) as i64);
            push(
                &mut nodes,
                "determinant",
                "subtract_diagonal_products",
                &["diagonal_ad", "diagonal_bc"],
                result.clone(),
            );
            (
                format!(
                    "Find the determinant of [[{}, {}], [{}, {}]].",
                    matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
                ),
                result,
                "determinant",
            )
        }
        Task::SolveLinearSystem2x2 { matrix, rhs } => {
            input(&mut nodes, "matrix", V::Matrix(*matrix));
            input(&mut nodes, "rhs", V::Vector(*rhs));
            let det = matrix[0][0] as i128 * matrix[1][1] as i128
                - matrix[0][1] as i128 * matrix[1][0] as i128;
            assert_ne!(det, 0);
            let dx = rhs[0] as i128 * matrix[1][1] as i128 - matrix[0][1] as i128 * rhs[1] as i128;
            let dy = matrix[0][0] as i128 * rhs[1] as i128 - rhs[0] as i128 * matrix[1][0] as i128;
            let x = exact_div(dx, det);
            let y = exact_div(dy, det);
            push(
                &mut nodes,
                "det",
                "system_coefficient_determinant",
                &["matrix"],
                V::Integer(det as i64),
            );
            push(
                &mut nodes,
                "det_x",
                "cramer_numerator_x",
                &["matrix", "rhs"],
                V::Integer(dx as i64),
            );
            push(
                &mut nodes,
                "det_y",
                "cramer_numerator_y",
                &["matrix", "rhs"],
                V::Integer(dy as i64),
            );
            let result = V::IntegerPair(x, y);
            push(
                &mut nodes,
                "solution",
                "cramer_rule",
                &["det", "det_x", "det_y"],
                result.clone(),
            );
            (
                format!(
                    "Solve the system ({})x + ({})y = {} and ({})x + ({})y = {}.",
                    matrix[0][0], matrix[0][1], rhs[0], matrix[1][0], matrix[1][1], rhs[1]
                ),
                result,
                "solution",
            )
        }
        Task::ComposeAffineEvaluation { a, b, c, d, x } => {
            for (id, value) in [("a", a), ("b", b), ("c", c), ("d", d), ("x", x)] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let inner = *a as i128 * *x as i128 + *b as i128;
            let outer = *c as i128 * inner + *d as i128;
            push(
                &mut nodes,
                "inner_value",
                "evaluate_inner_affine",
                &["a", "b", "x"],
                V::Integer(inner as i64),
            );
            let result = V::Integer(outer as i64);
            push(
                &mut nodes,
                "outer_value",
                "evaluate_outer_affine",
                &["c", "d", "inner_value"],
                result.clone(),
            );
            (
                format!(
                    "Let f(x) = {} and g(u) = {}. Evaluate g(f({x})).",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "u", *d)
                ),
                result,
                "outer_value",
            )
        }
        Task::SolveComposedAffine { a, b, c, d, target } => {
            for (id, value) in [("a", a), ("b", b), ("c", c), ("d", d), ("target", target)] {
                input(&mut nodes, id, V::Integer(*value));
            }
            let coefficient = *c as i128 * *a as i128;
            let constant = *c as i128 * *b as i128 + *d as i128;
            let difference = *target as i128 - constant;
            let solution = rational(difference, coefficient);
            push(
                &mut nodes,
                "composed_coefficient",
                "compose_affine_coefficients",
                &["a", "c"],
                V::Integer(coefficient as i64),
            );
            push(
                &mut nodes,
                "composed_constant",
                "compose_affine_constants",
                &["b", "c", "d"],
                V::Integer(constant as i64),
            );
            push(
                &mut nodes,
                "target_difference",
                "move_composed_constant",
                &["target", "composed_constant"],
                V::Integer(difference as i64),
            );
            push(
                &mut nodes,
                "solution",
                "solve_composed_affine_equation",
                &["composed_coefficient", "target_difference"],
                solution.clone(),
            );
            (
                format!(
                    "For f(x) = {} and g(u) = {}, solve g(f(x)) = {target}.",
                    format_linear(*a, "x", *b),
                    format_linear(*c, "u", *d)
                ),
                solution,
                "solution",
            )
        }
        Task::ComposeMatricesOnVector {
            outer,
            inner,
            vector,
        } => {
            input(&mut nodes, "outer", V::Matrix(*outer));
            input(&mut nodes, "inner", V::Matrix(*inner));
            input(&mut nodes, "vector", V::Vector(*vector));
            let product = multiply_2x2(*outer, *inner);
            let middle = [
                inner[0][0] as i128 * vector[0] as i128 + inner[0][1] as i128 * vector[1] as i128,
                inner[1][0] as i128 * vector[0] as i128 + inner[1][1] as i128 * vector[1] as i128,
            ];
            let _independent_composition = [
                product[0][0] as i128 * vector[0] as i128
                    + product[0][1] as i128 * vector[1] as i128,
                product[1][0] as i128 * vector[0] as i128
                    + product[1][1] as i128 * vector[1] as i128,
            ];
            push(
                &mut nodes,
                "inner_result",
                "apply_inner_matrix",
                &["inner", "vector"],
                V::Vector([middle[0] as i64, middle[1] as i64]),
            );
            let result = V::Vector([
                outer[0][0] * middle[0] as i64 + outer[0][1] * middle[1] as i64,
                outer[1][0] * middle[0] as i64 + outer[1][1] * middle[1] as i64,
            ]);
            push(
                &mut nodes,
                "outer_result",
                "apply_outer_matrix",
                &["outer", "inner_result"],
                result.clone(),
            );
            (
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
                result,
                "outer_result",
            )
        }
    };
    BuiltDerivation {
        question,
        answer,
        graph: ProofGraph {
            nodes,
            answer_node: answer_node.to_owned(),
        },
    }
}

fn multiply_2x2(a: [[i64; 2]; 2], b: [[i64; 2]; 2]) -> [[i64; 2]; 2] {
    let mut out = [[0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            out[i][j] =
                (a[i][0] as i128 * b[0][j] as i128 + a[i][1] as i128 * b[1][j] as i128) as i64;
        }
    }
    out
}

fn fmt_fraction(n: i64, d: i64) -> String {
    if d == 1 {
        n.to_string()
    } else {
        format!("{n}/{d}")
    }
}
fn fixed(value: i64, scale: u32) -> String {
    let divisor = 10_i64.pow(scale);
    let sign = if value < 0 { "-" } else { "" };
    let magnitude = value.abs();
    format!(
        "{sign}{}.{:0width$}",
        magnitude / divisor,
        magnitude % divisor,
        width = scale as usize
    )
}
fn dollars(cents: i64) -> String {
    format!("${}.{:02}", cents / 100, cents.abs() % 100)
}

pub fn verify_bank(texts: &[TextRow], metadata: &[MetadataRow]) -> Result<(), String> {
    if texts.len() != MAX_CANDIDATES || metadata.len() != MAX_CANDIDATES {
        return Err(format!(
            "expected exactly {MAX_CANDIDATES} aligned rows, found text={} metadata={}",
            texts.len(),
            metadata.len()
        ));
    }
    let mut ids = BTreeSet::new();
    let mut prompt_hashes = BTreeSet::new();
    let mut canonical_hashes = BTreeSet::new();
    let mut gap_counts = BTreeMap::<String, usize>::new();
    for (index, (text, row)) in texts.iter().zip(metadata).enumerate() {
        if row.row_index != index + 1 {
            return Err(format!("row index mismatch at {}", index + 1));
        }
        let (expected_gap, gap_start) = match index {
            0..=7 => ("A", 0),
            8..=13 => ("B", 8),
            14..=19 => ("C", 14),
            20..=25 => ("D", 20),
            26..=31 => ("E", 26),
            32..=37 => ("F", 32),
            _ => return Err(format!("unexpected row position {}", index + 1)),
        };
        if row.gap_id != expected_gap {
            return Err(format!("taxonomy order mismatch at row {}", index + 1));
        }
        let suffix = index - gap_start + 1;
        let expected_id = format!("cra-math-v1-{}-{suffix:02}", row.gap_id);
        if row.instance_id != expected_id || !ids.insert(row.instance_id.clone()) {
            return Err(format!(
                "unstable or duplicate instance id at row {}",
                index + 1
            ));
        }
        if row.status != STATUS {
            return Err(format!(
                "candidate admission status changed at {}",
                row.instance_id
            ));
        }
        if row.gap_id != row.instance.gap_id()
            || row.expression_schema != row.instance.expression_schema()
        {
            return Err(format!(
                "taxonomy or expression schema mismatch at {}",
                row.instance_id
            ));
        }
        *gap_counts.entry(row.gap_id.clone()).or_default() += 1;
        if row.question.trim().is_empty() || row.question.len() > 1200 {
            return Err(format!("question bounds failed at {}", row.instance_id));
        }
        let normalized = normalized_prompt(&row.question);
        let prompt_hash = sha256(normalized.as_bytes());
        if prompt_hash != row.prompt_sha256 {
            return Err(format!("prompt hash mismatch at {}", row.instance_id));
        }
        if !prompt_hashes.insert(prompt_hash) {
            return Err(format!(
                "duplicate normalized prompt at {}",
                row.instance_id
            ));
        }
        let canonical = serde_json::to_vec(&row.instance).map_err(|error| error.to_string())?;
        let canonical_hash = sha256(&canonical);
        if canonical_hash != row.canonical_instance_sha256 {
            return Err(format!(
                "canonical instance hash mismatch at {}",
                row.instance_id
            ));
        }
        if !canonical_hashes.insert(canonical_hash) {
            return Err(format!(
                "duplicate canonical task instance at {}",
                row.instance_id
            ));
        }
        let bytes = serde_json::to_vec(text).map_err(|error| error.to_string())?;
        if text.text.len() > MAX_TEXT_BYTES {
            return Err(format!("text length cap exceeded at {}", row.instance_id));
        }
        if sha256(text.text.as_bytes()) != row.text_sha256 {
            return Err(format!("model text hash mismatch at {}", row.instance_id));
        }
        if bytes.is_empty() {
            return Err(format!("empty text row at {}", row.instance_id));
        }
        validate_task_support(&row.instance)?;
        let proof = expected(&row.instance);
        if proof.question != row.question {
            return Err(format!(
                "question does not match typed instance at {}",
                row.instance_id
            ));
        }
        if proof.answer != row.answer {
            return Err(format!(
                "independent exact answer mismatch at {}",
                row.instance_id
            ));
        }
        validate_graph(
            &row.instance_id,
            &row.proof_graph,
            &proof.graph,
            &row.answer,
        )?;
        if text.text != render_text(&row.question, &row.proof_graph, &row.answer) {
            return Err(format!(
                "rendered worked solution does not match question, graph steps, and typed answer at {}",
                row.instance_id
            ));
        }
    }
    let expected_counts = [("A", 8), ("B", 6), ("C", 6), ("D", 6), ("E", 6), ("F", 6)];
    for (gap, count) in expected_counts {
        if gap_counts.get(gap) != Some(&count) {
            return Err(format!(
                "gap {gap} expected {count} rows, found {:?}",
                gap_counts.get(gap)
            ));
        }
    }
    Ok(())
}

fn validate_graph(
    id: &str,
    actual: &ProofGraph,
    expected: &ProofGraph,
    answer: &V,
) -> Result<(), String> {
    if actual.nodes.len() > MAX_GRAPH_NODES || actual.nodes.len() != expected.nodes.len() {
        return Err(format!("proof graph size mismatch at {id}"));
    }
    if actual.answer_node != expected.answer_node {
        return Err(format!("answer node mismatch at {id}"));
    }
    let mut positions = BTreeMap::new();
    for (position, node) in actual.nodes.iter().enumerate() {
        if positions.insert(node.id.as_str(), position).is_some() {
            return Err(format!("duplicate graph node at {id}"));
        }
        if node.id.is_empty() || node.operation.is_empty() {
            return Err(format!("empty graph identity at {id}"));
        }
        if node.operation == "given" {
            if !node.depends_on.is_empty() || node.explanation.is_some() {
                return Err(format!("malformed input leaf at {id}:{}", node.id));
            }
        } else if node.depends_on.is_empty()
            || node.explanation.as_deref().is_none_or(str::is_empty)
        {
            return Err(format!("incomplete work node at {id}:{}", node.id));
        }
        for dependency in &node.depends_on {
            let Some(dep_position) = positions.get(dependency.as_str()) else {
                return Err(format!(
                    "missing or forward dependency {dependency} at {id}:{}",
                    node.id
                ));
            };
            if *dep_position >= position {
                return Err(format!("non-topological edge at {id}:{}", node.id));
            }
        }
    }
    if actual.nodes.iter().zip(&expected.nodes).any(|(a, e)| {
        a.id != e.id
            || a.operation != e.operation
            || a.depends_on != e.depends_on
            || a.result != e.result
    }) {
        return Err(format!(
            "independent proof graph computation mismatch at {id}"
        ));
    }
    let final_node = actual
        .nodes
        .iter()
        .find(|node| node.id == actual.answer_node)
        .ok_or_else(|| format!("missing answer node at {id}"))?;
    if &final_node.result != answer {
        return Err(format!("answer node and typed answer disagree at {id}"));
    }
    let mut reachable = BTreeSet::new();
    let mut stack = vec![actual.answer_node.as_str()];
    while let Some(current) = stack.pop() {
        if !reachable.insert(current) {
            continue;
        }
        let item = actual
            .nodes
            .iter()
            .find(|node| node.id == current)
            .ok_or_else(|| format!("broken graph at {id}"))?;
        stack.extend(item.depends_on.iter().map(String::as_str));
    }
    if reachable.len() != actual.nodes.len() {
        return Err(format!("proof graph contains a disconnected node at {id}"));
    }
    Ok(())
}

fn validate_task_support(task: &Task) -> Result<(), String> {
    let in_small_range = |value: i64| value.unsigned_abs() < 10_000;
    let valid = match task {
        Task::FractionAdd {
            a_num,
            a_den,
            b_num,
            b_den,
        }
        | Task::FractionMultiply {
            a_num,
            a_den,
            b_num,
            b_den,
        } => {
            [*a_num, *a_den, *b_num, *b_den]
                .iter()
                .all(|n| in_small_range(*n))
                && *a_den > 0
                && *b_den > 0
        }
        Task::DecimalAdd {
            left_milli,
            right_milli,
        } => [*left_milli, *right_milli]
            .iter()
            .all(|n| in_small_range(*n)),
        Task::PercentOfMoney {
            amount_cents,
            percent_basis_points,
        } => {
            *amount_cents > 0
                && *amount_cents < 100_000
                && *percent_basis_points >= 0
                && *percent_basis_points <= 10_000
        }
        Task::ExpandBinomials { a, b, c, d } | Task::SolveLinearEquation { a, b, c, d } => {
            [*a, *b, *c, *d].iter().all(|n| in_small_range(*n)) && (a - c) != 0
        }
        Task::EvaluateQuadratic { a, b, c, x } => {
            [*a, *b, *c, *x].iter().all(|n| in_small_range(*n))
        }
        Task::AbsoluteEquation { center, distance } => {
            in_small_range(*center) && *distance > 0 && in_small_range(*distance)
        }
        Task::RestrictedCancellation { excluded, rhs } => {
            in_small_range(*excluded) && in_small_range(*rhs)
        }
        Task::PiecewiseEvaluation {
            threshold,
            x,
            low_slope,
            low_intercept,
            high_slope,
            high_intercept,
        } => [
            *threshold,
            *x,
            *low_slope,
            *low_intercept,
            *high_slope,
            *high_intercept,
        ]
        .iter()
        .all(|n| in_small_range(*n)),
        Task::DiscountThenTax {
            price_cents,
            discount_basis_points,
            tax_basis_points,
        } => {
            *price_cents > 0
                && *price_cents < 100_000
                && (0..=10_000).contains(discount_basis_points)
                && (0..=10_000).contains(tax_basis_points)
        }
        Task::RecipeScale {
            base_servings,
            target_servings,
            ingredient_milliliters,
        } => *base_servings > 0 && *target_servings > 0 && *ingredient_milliliters > 0,
        Task::TwoLegTravelTime {
            distance1_km,
            speed1_kph,
            distance2_km,
            speed2_kph,
        } => [*distance1_km, *speed1_kph, *distance2_km, *speed2_kph]
            .iter()
            .all(|n| *n > 0),
        Task::MatrixVector { matrix, vector } => matrix
            .iter()
            .flatten()
            .chain(vector.iter())
            .all(|n| in_small_range(*n)),
        Task::ComposeMatricesOnVector {
            outer,
            inner,
            vector,
        } => outer
            .iter()
            .flatten()
            .chain(inner.iter().flatten())
            .chain(vector.iter())
            .all(|n| in_small_range(*n)),
        Task::Determinant2x2 { matrix } => matrix.iter().flatten().all(|n| in_small_range(*n)),
        Task::SolveLinearSystem2x2 { matrix, rhs } => {
            matrix
                .iter()
                .flatten()
                .chain(rhs.iter())
                .all(|n| in_small_range(*n))
                && matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0] != 0
        }
        Task::ComposeAffineEvaluation { a, b, c, d, x } => {
            [*a, *b, *c, *d, *x].iter().all(|n| in_small_range(*n))
        }
        Task::SolveComposedAffine { a, b, c, d, target } => {
            [*a, *b, *c, *d, *target].iter().all(|n| in_small_range(*n)) && a * c != 0
        }
    };
    if valid {
        Ok(())
    } else {
        Err(format!(
            "parameter support bound failed for {}",
            task.expression_schema()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cases, generator};

    #[test]
    fn independently_verifies_every_candidate_and_graph() {
        let tasks = cases::cases();
        let mut texts = Vec::new();
        let mut metadata = Vec::new();
        for (index, task) in tasks.iter().enumerate() {
            let built = generator::derive(task);
            let text = render_text(&built.question, &built.graph, &built.answer);
            let bytes = serde_json::to_vec(task).unwrap();
            let prompt_sha256 = sha256(normalized_prompt(&built.question).as_bytes());
            metadata.push(MetadataRow {
                row_index: index + 1,
                instance_id: String::new(),
                status: STATUS.to_owned(),
                gap_id: task.gap_id().to_owned(),
                expression_schema: task.expression_schema().to_owned(),
                question: built.question.clone(),
                prompt_sha256,
                canonical_instance_sha256: sha256(&bytes),
                text_sha256: sha256(text.as_bytes()),
                instance: task.clone(),
                answer: built.answer,
                proof_graph: built.graph,
            });
            texts.push(TextRow { text });
        }
        assert_eq!(tasks.len(), MAX_CANDIDATES);
        for (index, row) in metadata.iter_mut().enumerate() {
            let count = match row.gap_id.as_str() {
                "A" => index + 1,
                "B" => index - 7,
                "C" => index - 13,
                "D" => index - 19,
                "E" => index - 25,
                "F" => index - 31,
                _ => unreachable!(),
            };
            row.instance_id = format!("cra-math-v1-{}-{count:02}", row.gap_id);
        }
        verify_bank(&texts, &metadata).unwrap();
    }

    #[test]
    fn rejects_wrong_answers_broken_edges_and_tampered_worked_text() {
        let bank = crate::bank::build().unwrap();

        let mut wrong_answer = bank.metadata_rows.clone();
        if let V::MoneyCents(amount) = &wrong_answer[20].answer {
            wrong_answer[20].answer = V::MoneyCents(*amount + 1);
        }
        assert!(verify_bank(&bank.text_rows, &wrong_answer).is_err());

        let mut broken_graph = bank.metadata_rows.clone();
        broken_graph[32]
            .proof_graph
            .nodes
            .last_mut()
            .unwrap()
            .depends_on = vec!["missing_node".into()];
        assert!(verify_bank(&bank.text_rows, &broken_graph).is_err());

        let mut false_work = bank.text_rows.clone();
        false_work[0].text = false_work[0]
            .text
            .replace("which reduces to 19/12", "which reduces to 18/12");
        assert!(verify_bank(&false_work, &bank.metadata_rows).is_err());
    }
}
