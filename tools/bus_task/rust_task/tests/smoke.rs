use nyx::eval;

#[test]
fn basic_arithmetic() {
    assert_eq!(eval("(2+3)*4", 0), Ok(20));
    assert_eq!(eval("2*2", 0), Ok(4));
}

#[test]
fn variable_and_calls() {
    assert_eq!(eval("x*2", 5), Ok(10));
    assert_eq!(eval("min(1, 2)", 0), Ok(1));
}

#[test]
fn comparisons() {
    assert_eq!(eval("2 < 3", 0), Ok(1));
    assert_eq!(eval("2 == 3", 0), Ok(0));
}
