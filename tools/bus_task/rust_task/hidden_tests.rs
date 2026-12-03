#[test]
fn case_00() { assert_eq!(nyx::eval("2+3*4", 0), Ok(20i64), "2+3*4"); }

#[test]
fn case_01() { assert_eq!(nyx::eval("2*3+4", 0), Ok(14i64), "2*3+4"); }

#[test]
fn case_02() { assert_eq!(nyx::eval("2+3+4*2", 0), Ok(18i64), "2+3+4*2"); }

#[test]
fn case_03() { assert_eq!(nyx::eval("10-2-3*2", 0), Ok(10i64), "10-2-3*2"); }

#[test]
fn case_04() { assert_eq!(nyx::eval("2^3+1", 0), Ok(16i64), "2^3+1"); }

#[test]
fn case_05() { assert_eq!(nyx::eval("2+3^2", 0), Ok(25i64), "2+3^2"); }

#[test]
fn case_06() { assert_eq!(nyx::eval("2*2^3", 0), Ok(64i64), "2*2^3"); }

#[test]
fn case_07() { assert_eq!(nyx::eval("-2^2", 0), Ok(4i64), "-2^2"); }

#[test]
fn case_08() { assert!(nyx::eval("2^-1", 0).is_err(), "2^-1"); }

#[test]
fn case_09() { assert_eq!(nyx::eval("2^3^2", 0), Ok(512i64), "2^3^2"); }

#[test]
fn case_10() { assert_eq!(nyx::eval("--3", 0), Ok(3i64), "--3"); }

#[test]
fn case_11() { assert_eq!(nyx::eval("-2*3", 0), Ok(-6i64), "-2*3"); }

#[test]
fn case_12() { assert_eq!(nyx::eval("-2+3", 0), Ok(1i64), "-2+3"); }

#[test]
fn case_13() { assert_eq!(nyx::eval("-7/2", 0), Ok(-4i64), "-7/2"); }

#[test]
fn case_14() { assert_eq!(nyx::eval("7/-2", 0), Ok(-4i64), "7/-2"); }

#[test]
fn case_15() { assert_eq!(nyx::eval("-7/-2", 0), Ok(3i64), "-7/-2"); }

#[test]
fn case_16() { assert_eq!(nyx::eval("-7%2", 0), Ok(1i64), "-7%2"); }

#[test]
fn case_17() { assert_eq!(nyx::eval("7%-2", 0), Ok(-1i64), "7%-2"); }

#[test]
fn case_18() { assert!(nyx::eval("1<2<3", 0).is_err(), "1<2<3"); }

#[test]
fn case_19() { assert_eq!(nyx::eval("2<3", 0), Ok(1i64), "2<3"); }

#[test]
fn case_20() { assert_eq!(nyx::eval("3<=2", 0), Ok(0i64), "3<=2"); }

#[test]
fn case_21() { assert_eq!(nyx::eval("2!=3", 0), Ok(1i64), "2!=3"); }

#[test]
fn case_22() { assert_eq!(nyx::eval("0&&1/0", 0), Ok(0i64), "0&&1/0"); }

#[test]
fn case_23() { assert_eq!(nyx::eval("1||1/0", 0), Ok(1i64), "1||1/0"); }

#[test]
fn case_24() { assert_eq!(nyx::eval("2&&3", 0), Ok(1i64), "2&&3"); }

#[test]
fn case_25() { assert_eq!(nyx::eval("0||0", 0), Ok(0i64), "0||0"); }

#[test]
fn case_26() { assert_eq!(nyx::eval("gcd(12,18)", 0), Ok(6i64), "gcd(12,18)"); }

#[test]
fn case_27() { assert_eq!(nyx::eval("gcd(0,0)", 0), Ok(0i64), "gcd(0,0)"); }

#[test]
fn case_28() { assert_eq!(nyx::eval("gcd(-12,18)", 0), Ok(6i64), "gcd(-12,18)"); }

#[test]
fn case_29() { assert_eq!(nyx::eval("min(-3,2)", 0), Ok(-3i64), "min(-3,2)"); }

#[test]
fn case_30() { assert_eq!(nyx::eval("max(-3,2)", 0), Ok(2i64), "max(-3,2)"); }

#[test]
fn case_31() { assert_eq!(nyx::eval("9223372036854775807+1", 0), Ok(-9223372036854775808i64), "9223372036854775807+1"); }

#[test]
fn case_32() { assert_eq!(nyx::eval("2^63", 0), Ok(-9223372036854775808i64), "2^63"); }

#[test]
fn case_33() { assert_eq!(nyx::eval("  ( x + 1 ) * 2 ", 3), Ok(8i64), "  ( x + 1 ) * 2 "); }

#[test]
fn case_34() { assert!(nyx::eval("1+", 0).is_err(), "1+"); }

#[test]
fn case_35() { assert!(nyx::eval("", 0).is_err(), ""); }

#[test]
fn case_36() { assert!(nyx::eval("foo", 0).is_err(), "foo"); }

#[test]
fn case_37() { assert!(nyx::eval("1 2", 0).is_err(), "1 2"); }

#[test]
fn case_38() { assert!(nyx::eval("2^-3", 0).is_err(), "2^-3"); }
