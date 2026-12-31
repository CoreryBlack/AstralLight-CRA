use cra_ucb::*;
fn main() {
    for a in ARMS.chars() {
        let mut m = models::Model::start(&prior("val", 101, a, "feedback"), "main").unwrap();
        println!("{a} {}", m.save().len());
        m.learn(6, &[1., 2.], 3.);
    }
}
