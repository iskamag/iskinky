#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Err {
    Parse(usize),
    DivZero,
    BadExponent,
    UnknownVar,
}

pub fn eval(src: &str, x: i64) -> Result<i64, Err> {
    let _ = (src, x);
    todo!("implement the Nyx evaluator")
}
