//! The closed expression language of engine profiles (`engine-profiles.md` §6).
//!
//! Unsigned integers and booleans only. Integer arithmetic is checked: overflow, a negative
//! result, division by zero or an inexact division (`/` is exact) is an evaluation error, never a
//! wrapped value. Names are typed, and a profile is rejected when it loads if an expression uses
//! an unknown name or mixes types ([`check`]), so a typo can't quietly refuse every split.
//!
//! ```text
//! expr   := or ('?' expr ':' expr)?
//! or     := and ('||' and)*
//! and    := eq ('&&' eq)*
//! eq     := cmp (('==' | '!=') cmp)*
//! cmp    := add (('<' | '<=' | '>' | '>=') add)*
//! add    := mul (('+' | '-') mul)*
//! mul    := unary (('*' | '/' | '%') unary)*
//! unary  := '!' unary | atom
//! atom   := integer | name | func '(' expr (',' expr)* ')' | '(' expr ')'
//! func   := round_up | gcd | lcm
//! ```
//! `name` is letters, digits, `_` and `.` (`heads.q`). `true` and `false` are booleans.

/// Most AST nodes in one expression.
pub const MAX_NODES: usize = 256;
/// Deepest nesting in one expression.
pub const MAX_DEPTH: usize = 16;

/// A value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// An unsigned integer.
    Int(u64),
    /// A boolean.
    Bool(bool),
}

/// A type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// Unsigned integer.
    Int,
    /// Boolean.
    Bool,
}

/// Binary operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/` (exact)
    Div,
    /// `%`
    Rem,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

/// Built-in functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    /// `round_up(x, m)`: the least multiple of `m` that is at least `x`.
    RoundUp,
    /// `gcd(a, b)`
    Gcd,
    /// `lcm(a, b)`
    Lcm,
}

/// An expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// An integer literal.
    Int(u64),
    /// A boolean literal.
    Bool(bool),
    /// A name, looked up at evaluation.
    Name(String),
    /// `!e`
    Not(Box<Expr>),
    /// `a op b`
    Bin(Op, Box<Expr>, Box<Expr>),
    /// `c ? a : b`
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `f(a, b)`
    Call(Func, Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Int(u64),
    Name(String),
    Sym(&'static str),
}

const SYMS: [&str; 19] = [
    "&&", "||", "==", "!=", "<=", ">=", "<", ">", "+", "-", "*", "/", "%", "!", "?", ":", "(", ")",
    ",",
];

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() {
            let start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let n = src[start..i]
                .parse::<u64>()
                .map_err(|_| format!("integer {:?} out of range", &src[start..i]))?;
            out.push(Tok::Int(n));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                i += 1;
            }
            out.push(Tok::Name(src[start..i].to_owned()));
        } else if let Some(s) = SYMS.iter().find(|s| src[i..].starts_with(**s)) {
            out.push(Tok::Sym(s));
            i += s.len();
        } else {
            return Err(format!("unexpected character {:?}", c as char));
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    nodes: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn eat(&mut self, s: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Sym(x)) if *x == s) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, s: &str) -> Result<(), String> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!("expected {s:?}"))
        }
    }

    fn node(&mut self, depth: usize) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(format!("expression has more than {MAX_NODES} nodes"));
        }
        if depth > MAX_DEPTH {
            return Err(format!("expression nests deeper than {MAX_DEPTH}"));
        }
        Ok(())
    }

    fn expr(&mut self, d: usize) -> Result<Expr, String> {
        if d > MAX_DEPTH {
            return Err(format!("expression nests deeper than {MAX_DEPTH}"));
        }
        let c = self.binary(0, d)?;
        if self.eat("?") {
            let a = self.expr(d + 1)?;
            self.expect(":")?;
            let b = self.expr(d + 1)?;
            self.node(d)?;
            return Ok(Expr::If(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(c)
    }

    /// Precedence climbing over the binary levels, loosest first.
    fn binary(&mut self, level: usize, d: usize) -> Result<Expr, String> {
        const LEVELS: [&[(&str, Op)]; 6] = [
            &[("||", Op::Or)],
            &[("&&", Op::And)],
            &[("==", Op::Eq), ("!=", Op::Ne)],
            &[("<=", Op::Le), (">=", Op::Ge), ("<", Op::Lt), (">", Op::Gt)],
            &[("+", Op::Add), ("-", Op::Sub)],
            &[("*", Op::Mul), ("/", Op::Div), ("%", Op::Rem)],
        ];
        if level == LEVELS.len() {
            return self.unary(d);
        }
        let mut lhs = self.binary(level + 1, d)?;
        'outer: loop {
            for (s, op) in LEVELS[level] {
                if self.eat(s) {
                    let rhs = self.binary(level + 1, d)?;
                    self.node(d)?;
                    lhs = Expr::Bin(*op, Box::new(lhs), Box::new(rhs));
                    continue 'outer;
                }
            }
            return Ok(lhs);
        }
    }

    fn unary(&mut self, d: usize) -> Result<Expr, String> {
        self.node(d)?;
        if self.eat("!") {
            if d + 1 > MAX_DEPTH {
                return Err(format!("expression nests deeper than {MAX_DEPTH}"));
            }
            return Ok(Expr::Not(Box::new(self.unary(d + 1)?)));
        }
        match self.peek().cloned() {
            Some(Tok::Int(n)) => {
                self.pos += 1;
                Ok(Expr::Int(n))
            }
            Some(Tok::Name(n)) => {
                self.pos += 1;
                let func = match n.as_str() {
                    "true" => return Ok(Expr::Bool(true)),
                    "false" => return Ok(Expr::Bool(false)),
                    "round_up" => Some(Func::RoundUp),
                    "gcd" => Some(Func::Gcd),
                    "lcm" => Some(Func::Lcm),
                    _ => None,
                };
                let Some(f) = func else {
                    return Ok(Expr::Name(n));
                };
                self.expect("(")?;
                let a = self.expr(d + 1)?;
                self.expect(",")?;
                let b = self.expr(d + 1)?;
                self.expect(")")?;
                Ok(Expr::Call(f, Box::new(a), Box::new(b)))
            }
            Some(Tok::Sym("(")) => {
                self.pos += 1;
                let e = self.expr(d + 1)?;
                self.expect(")")?;
                Ok(e)
            }
            other => Err(format!("unexpected {other:?}")),
        }
    }
}

/// Parse an expression.
///
/// # Errors
/// A message for a syntax error, or an expression over [`MAX_NODES`] or [`MAX_DEPTH`].
pub fn parse(src: &str) -> Result<Expr, String> {
    let mut p = Parser {
        toks: lex(src)?,
        pos: 0,
        nodes: 0,
    };
    let e = p.expr(0)?;
    if p.pos != p.toks.len() {
        return Err(format!(
            "unexpected {:?} after the expression",
            p.toks[p.pos]
        ));
    }
    Ok(e)
}

/// The type of `e`, with names typed by `names`.
///
/// # Errors
/// An unknown name, or an operator applied to the wrong types.
pub fn check(e: &Expr, names: &dyn Fn(&str) -> Option<Ty>) -> Result<Ty, String> {
    let want = |e: &Expr, t: Ty| -> Result<(), String> {
        let got = check(e, names)?;
        if got == t {
            Ok(())
        } else {
            Err(format!("expected {t:?}, found {got:?}"))
        }
    };
    match e {
        Expr::Int(_) => Ok(Ty::Int),
        Expr::Bool(_) => Ok(Ty::Bool),
        Expr::Name(n) => names(n).ok_or_else(|| format!("unknown name {n:?}")),
        Expr::Not(a) => want(a, Ty::Bool).map(|()| Ty::Bool),
        Expr::Call(_, a, b) => {
            want(a, Ty::Int)?;
            want(b, Ty::Int)?;
            Ok(Ty::Int)
        }
        Expr::If(c, a, b) => {
            want(c, Ty::Bool)?;
            let t = check(a, names)?;
            want(b, t)?;
            Ok(t)
        }
        Expr::Bin(op, a, b) => match op {
            Op::And | Op::Or => {
                want(a, Ty::Bool)?;
                want(b, Ty::Bool)?;
                Ok(Ty::Bool)
            }
            Op::Eq | Op::Ne => {
                let t = check(a, names)?;
                want(b, t)?;
                Ok(Ty::Bool)
            }
            Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                want(a, Ty::Int)?;
                want(b, Ty::Int)?;
                Ok(Ty::Bool)
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Rem => {
                want(a, Ty::Int)?;
                want(b, Ty::Int)?;
                Ok(Ty::Int)
            }
        },
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Evaluate `e`, with names valued by `env`. Assumes [`check`] passed.
///
/// # Errors
/// Overflow, a negative result, division by zero, an inexact `/`, or an unbound name.
pub fn eval(e: &Expr, env: &dyn Fn(&str) -> Option<Value>) -> Result<Value, String> {
    let int = |e: &Expr| match eval(e, env)? {
        Value::Int(n) => Ok(n),
        Value::Bool(_) => Err("expected an integer".to_owned()),
    };
    let boolean = |e: &Expr| match eval(e, env)? {
        Value::Bool(b) => Ok(b),
        Value::Int(_) => Err("expected a boolean".to_owned()),
    };
    let overflow = || "integer overflow".to_owned();
    Ok(match e {
        Expr::Int(n) => Value::Int(*n),
        Expr::Bool(b) => Value::Bool(*b),
        Expr::Name(n) => env(n).ok_or_else(|| format!("{n:?} has no value here"))?,
        Expr::Not(a) => Value::Bool(!boolean(a)?),
        Expr::If(c, a, b) => {
            if boolean(c)? {
                eval(a, env)?
            } else {
                eval(b, env)?
            }
        }
        Expr::Call(f, a, b) => {
            let (x, y) = (int(a)?, int(b)?);
            Value::Int(match f {
                Func::Gcd => gcd(x, y),
                Func::Lcm => {
                    if x == 0 || y == 0 {
                        0
                    } else {
                        (x / gcd(x, y)).checked_mul(y).ok_or_else(overflow)?
                    }
                }
                Func::RoundUp => {
                    if y == 0 {
                        return Err("round_up to a multiple of 0".to_owned());
                    }
                    x.div_ceil(y).checked_mul(y).ok_or_else(overflow)?
                }
            })
        }
        Expr::Bin(op, a, b) => match op {
            Op::And => Value::Bool(boolean(a)? && boolean(b)?),
            Op::Or => Value::Bool(boolean(a)? || boolean(b)?),
            Op::Eq => Value::Bool(eval(a, env)? == eval(b, env)?),
            Op::Ne => Value::Bool(eval(a, env)? != eval(b, env)?),
            _ => {
                let (x, y) = (int(a)?, int(b)?);
                match op {
                    Op::Lt => Value::Bool(x < y),
                    Op::Le => Value::Bool(x <= y),
                    Op::Gt => Value::Bool(x > y),
                    Op::Ge => Value::Bool(x >= y),
                    Op::Add => Value::Int(x.checked_add(y).ok_or_else(overflow)?),
                    Op::Sub => Value::Int(
                        x.checked_sub(y)
                            .ok_or_else(|| format!("{x} - {y} is negative"))?,
                    ),
                    Op::Mul => Value::Int(x.checked_mul(y).ok_or_else(overflow)?),
                    Op::Div | Op::Rem if y == 0 => return Err("division by zero".to_owned()),
                    Op::Div if x % y != 0 => return Err(format!("{x} / {y} is not exact")),
                    Op::Div => Value::Int(x / y),
                    Op::Rem => Value::Int(x % y),
                    Op::And | Op::Or | Op::Eq | Op::Ne => unreachable!(),
                }
            }
        },
    })
}

/// The names `e` reads.
pub fn names(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Int(_) | Expr::Bool(_) => {}
        Expr::Name(n) => {
            if !out.contains(n) {
                out.push(n.clone());
            }
        }
        Expr::Not(a) => names(a, out),
        Expr::Bin(_, a, b) | Expr::Call(_, a, b) => {
            names(a, out);
            names(b, out);
        }
        Expr::If(c, a, b) => {
            names(c, out);
            names(a, out);
            names(b, out);
        }
    }
}
