use cra_ucb::{models::Model, *};
fn main() -> R<()> {
    for a in ARMS.chars() {
        let mut m = Model::init(a, 101, 1)?;
        for round in 0..2 {
            let start = meter();
            for i in 0..13 {
                if i > 7 {
                    m.choose(&[-2., 3.]);
                }
                let x = (i as f64) - 6.;
                m.predict(x);
                let _ = m.learn(x, 3. + x * x, round == 0);
                let v = m.save();
                let mut r = Model::restore(&v)?;
                assert_eq!(v, r.save());
                assert_eq!(r.predict(-1.), m.predict(-1.));
            }
            eprintln!(
                "{a} {round} {} bytes {} counts {:?}",
                meter()[0] - start[0],
                m.save().len(),
                m.counts()
            );
            m.reset();
        }
    }
    Ok(())
}
