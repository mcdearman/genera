//! A stand-in for Genera's server, answering its API with placeholder pictures.
//!
//! ```sh
//! cargo run -p genera-mock -- [--addr 127.0.0.1:8770] [--seconds 3]
//! ```

fn main() {
    let mut addr = "127.0.0.1:8770".to_owned();
    let mut seconds = 3.0f32;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--addr" => addr = args.next().expect("--addr <host:port>"),
            "--seconds" => seconds = args.next().and_then(|s| s.parse().ok()).expect("--seconds <how long a job takes>"),
            _ => {
                eprintln!("usage: genera-mock [--addr 127.0.0.1:8770] [--seconds 3]");
                std::process::exit(2);
            }
        }
    }
    let mock = genera_mock::start(&addr, seconds).unwrap_or_else(|e| {
        eprintln!("genera-mock: cannot listen on {addr}: {e}");
        std::process::exit(1);
    });
    println!("genera-mock: Genera's API on {}/v1, jobs taking {seconds} s", mock.url());
    loop {
        std::thread::park();
    }
}
