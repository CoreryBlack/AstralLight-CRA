use crate::model::Task;

pub fn cases() -> Vec<Task> {
    vec![
        Task::FractionAdd {
            a_num: 3,
            a_den: 4,
            b_num: 5,
            b_den: 6,
        },
        Task::FractionAdd {
            a_num: 7,
            a_den: 10,
            b_num: -2,
            b_den: 15,
        },
        Task::FractionMultiply {
            a_num: 7,
            a_den: 9,
            b_num: 27,
            b_den: 35,
        },
        Task::FractionMultiply {
            a_num: -5,
            a_den: 12,
            b_num: 18,
            b_den: 25,
        },
        Task::DecimalAdd {
            left_milli: 1_250,
            right_milli: 875,
        },
        Task::DecimalAdd {
            left_milli: 3_400,
            right_milli: 65,
        },
        Task::PercentOfMoney {
            amount_cents: 8_000,
            percent_basis_points: 1_250,
        },
        Task::PercentOfMoney {
            amount_cents: 24_000,
            percent_basis_points: 1_750,
        },
        Task::ExpandBinomials {
            a: 2,
            b: -3,
            c: 1,
            d: 4,
        },
        Task::ExpandBinomials {
            a: -1,
            b: 5,
            c: 3,
            d: -2,
        },
        Task::SolveLinearEquation {
            a: 7,
            b: -5,
            c: 2,
            d: 10,
        },
        Task::SolveLinearEquation {
            a: 3,
            b: 11,
            c: -1,
            d: -1,
        },
        Task::EvaluateQuadratic {
            a: 3,
            b: -2,
            c: 5,
            x: -3,
        },
        Task::EvaluateQuadratic {
            a: -2,
            b: 7,
            c: -1,
            x: 4,
        },
        Task::AbsoluteEquation {
            center: 2,
            distance: 5,
        },
        Task::AbsoluteEquation {
            center: -4,
            distance: 3,
        },
        Task::RestrictedCancellation {
            excluded: 3,
            rhs: 11,
        },
        Task::RestrictedCancellation {
            excluded: -2,
            rhs: -4,
        },
        Task::PiecewiseEvaluation {
            threshold: 3,
            x: 3,
            low_slope: 2,
            low_intercept: 1,
            high_slope: 5,
            high_intercept: 7,
        },
        Task::PiecewiseEvaluation {
            threshold: 3,
            x: 5,
            low_slope: 2,
            low_intercept: 1,
            high_slope: 3,
            high_intercept: -2,
        },
        Task::DiscountThenTax {
            price_cents: 8_000,
            discount_basis_points: 1_250,
            tax_basis_points: 500,
        },
        Task::DiscountThenTax {
            price_cents: 12_500,
            discount_basis_points: 2_000,
            tax_basis_points: 1_000,
        },
        Task::RecipeScale {
            base_servings: 4,
            target_servings: 10,
            ingredient_milliliters: 300,
        },
        Task::RecipeScale {
            base_servings: 6,
            target_servings: 8,
            ingredient_milliliters: 450,
        },
        Task::TwoLegTravelTime {
            distance1_km: 90,
            speed1_kph: 60,
            distance2_km: 30,
            speed2_kph: 60,
        },
        Task::TwoLegTravelTime {
            distance1_km: 100,
            speed1_kph: 80,
            distance2_km: 50,
            speed2_kph: 100,
        },
        Task::MatrixVector {
            matrix: [[2, -1], [3, 4]],
            vector: [5, 2],
        },
        Task::MatrixVector {
            matrix: [[-2, 3], [1, 5]],
            vector: [4, -1],
        },
        Task::Determinant2x2 {
            matrix: [[4, 7], [2, 5]],
        },
        Task::Determinant2x2 {
            matrix: [[-3, 2], [6, -1]],
        },
        Task::SolveLinearSystem2x2 {
            matrix: [[2, 1], [1, -1]],
            rhs: [7, 2],
        },
        Task::SolveLinearSystem2x2 {
            matrix: [[3, -2], [5, 1]],
            rhs: [8, 9],
        },
        Task::ComposeAffineEvaluation {
            a: 2,
            b: 3,
            c: 3,
            d: -1,
            x: 4,
        },
        Task::ComposeAffineEvaluation {
            a: -1,
            b: 4,
            c: 2,
            d: 5,
            x: 7,
        },
        Task::SolveComposedAffine {
            a: 2,
            b: 3,
            c: 3,
            d: -1,
            target: 26,
        },
        Task::SolveComposedAffine {
            a: -1,
            b: 4,
            c: 2,
            d: 5,
            target: 13,
        },
        Task::ComposeMatricesOnVector {
            outer: [[1, 2], [0, 1]],
            inner: [[2, 0], [1, 3]],
            vector: [1, 2],
        },
        Task::ComposeMatricesOnVector {
            outer: [[0, 1], [-1, 2]],
            inner: [[1, 1], [2, 0]],
            vector: [3, -1],
        },
    ]
}
