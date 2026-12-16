//! One experiment per stream. EOF cancels the session.
use fulcrum_control::contact_lab::Controller;
use std::io::{self, BufRead};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let mut policy = Controller::new(serde_json::from_str(&lines.next().ok_or("missing plan")??)?)?;
    for line in lines {
        let command = policy.tick(&serde_json::from_str(&line?)?);
        println!("{}", serde_json::to_string(&command)?);
        if command.done {
            break;
        }
    }
    Ok(())
}
