//! Local process adapter for the visual control loop.
use fulcrum_control::visual_servo::{Device, ResultT, run};
use std::io::{self, BufRead, Write};
struct Stdio;
fn receive<T: serde::de::DeserializeOwned>() -> ResultT<T> {
    let mut l = String::new();
    io::stdin().lock().read_line(&mut l).map_err(|_| "pipe")?;
    serde_json::from_str(&l).map_err(|_| "invalid input")
}
impl Device for Stdio {
    fn read(&mut self, msg: serde_json::Value) -> ResultT<Vec<f64>> {
        println!("{msg}");
        io::stdout().flush().map_err(|_| "pipe")?;
        let v: Vec<f64> = receive()?;
        if !v.iter().all(|x| x.is_finite()) {
            return Err("invalid sensor");
        }
        Ok(v)
    }
}
fn main() -> ResultT<()> {
    let result = run(Stdio, receive()?, receive()?)?;
    println!("{result}");
    Ok(())
}
