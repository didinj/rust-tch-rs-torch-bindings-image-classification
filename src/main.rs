// use tch::{ Tensor, Device, Kind };

// fn main() {
//     // Create a simple tensor using Tensor::from_slice
//     let data = [1.0f32, 2.0, 3.0, 4.0, 5.0];
//     let tensor = Tensor::from_slice(&data);
//     println!("Tensor: {:?}", tensor);

//     // Check available device
//     let device = Device::cuda_if_available();
//     println!("Using device: {:?}", device);

//     // Move tensor to the device and perform a simple operation
//     let tensor_on_device = tensor.to_device(device);
//     let result = &tensor_on_device * 2;
//     println!("Tensor * 2 = {:?}", result);
// }

// fn main() {
//     // Create a tensor of random values
//     let random_tensor = Tensor::randn([3, 3], (Kind::Float, Device::Cpu));
//     println!("Random tensor:\n{:?}", random_tensor);

//     // Create a tensor filled with zeros
//     let zeros = Tensor::zeros([2, 4], (Kind::Float, Device::Cpu));
//     println!("Zeros tensor:\n{:?}", zeros);

//     // Perform arithmetic operations
//     let ones = Tensor::ones([2, 4], (Kind::Float, Device::Cpu));
//     let sum = &zeros + &ones;
//     println!("Sum of zeros + ones:\n{:?}", sum);

//     // Matrix multiplication
//     let a = Tensor::randn([2, 3], (Kind::Float, Device::Cpu));
//     let b = Tensor::randn([3, 2], (Kind::Float, Device::Cpu));
//     let result = a.matmul(&b);
//     println!("Matrix multiplication result:\n{:?}", result);
// }

// use anyhow::Result;
// use tch::{ Device, nn, vision::resnet };

// fn main() -> Result<()> {
//     // Choose device (CPU or CUDA)
//     let device = Device::cuda_if_available();
//     println!("Using device: {:?}", device);

//     // Create a variable store
//     let vs = nn::VarStore::new(device);

//     // Load ResNet18 model with pretrained weights
//     let _model = resnet::resnet18(&vs.root(), 1);

//     println!("{:?}", _model);
//     println!("✅ ResNet18 model loaded successfully!");
//     Ok(())
// }

// use anyhow::Result;
// use tch::{ Device, nn::{ self, ModuleT }, vision::{ imagenet, resnet } };

// fn main() -> Result<()> {
//     // Choose device (CPU or CUDA)
//     let device = Device::cuda_if_available();
//     println!("Using device: {:?}", device);

//     // Create a variable store
//     let vs = nn::VarStore::new(device);

//     // Load ResNet18 model
//     let model = resnet::resnet18(&vs.root(), 1);

//     // Load and preprocess an image
//     let image = imagenet::load_image_and_resize224("grass.jpg")?; // Result<Tensor>
//     let image = imagenet::normalize(&image)?; // <- normalize() also returns Result<Tensor>

//     let input_tensor = image
//         .unsqueeze(0) // add batch dimension
//         .to_device(device);

//     // Run inference
//     let output = model.forward_t(&input_tensor, false);
//     let predicted = output.argmax(1, false);
//     let class_idx = predicted.int64_value(&[0]);

//     println!("🧠 Predicted class index: {}", class_idx);

//     // Load ImageNet labels manually
//     let labels: Vec<&str> = include_str!("imagenet_classes.txt").lines().collect();
//     println!("🐾 Predicted class label: {}", labels[class_idx as usize]);

//     Ok(())
// }

// use anyhow::Result;
// use tch::{ Device, Kind, Tensor, nn::{ self, ModuleT }, no_grad, vision::{ imagenet, resnet } };

// fn main() -> Result<()> {
//     // Choose device (CPU or CUDA)
//     let device = Device::cuda_if_available();
//     println!("Using device: {:?}", device);

//     // Create variable store
//     let vs = nn::VarStore::new(device);

//     // Load ResNet18 (1000 classes for ImageNet)
//     let model = resnet::resnet18(&vs.root(), 1000);

//     // Load and preprocess an image
//     let image = imagenet::load_image_and_resize224("grass.jpg")?;
//     let image = imagenet::normalize(&image)?;
//     let input_tensor = image.unsqueeze(0).to_device(device);

//     // Disable gradients during inference
//     let output = no_grad(|| model.forward_t(&input_tensor, false));

//     // Apply softmax to get probabilities
//     let probabilities = output.softmax(-1, Kind::Float);

//     // Get top-5 predictions
//     let (top_probs, top_indices) = probabilities.topk(5, 1, true, true);

//     // Convert tensors to Rust Vecs
//     let top_probs: Vec<f32> = top_probs.squeeze().try_into()?;
//     let top_indices: Vec<i64> = top_indices.squeeze().try_into()?;

//     // Load labels from a local file (imagenet_classes.txt)
//     let labels: Vec<&str> = include_str!("imagenet_classes.txt").lines().collect();

//     println!("\n🏆 Top-5 Predictions:");
//     for (i, (&idx, &prob)) in top_indices.iter().zip(top_probs.iter()).enumerate() {
//         println!("{:>2}. {:<30} — {:.2}%", i + 1, labels[idx as usize], prob * 100.0);
//     }

//     Ok(())
// }

// use anyhow::Result;
// use tch::{ CModule, Device, no_grad, vision::imagenet, Kind, Tensor };

// fn main() -> Result<()> {
//     // Choose device (CPU or CUDA)
//     let device = Device::cuda_if_available();
//     println!("Using device: {:?}", device);

//     // Load pretrained model exported from PyTorch
//     let model = CModule::load_on_device("resnet18.pt", device)?;

//     // Load and preprocess an image
//     let image = imagenet::load_image_and_resize224("grass.jpg")?;
//     let image = imagenet::normalize(&image)?;
//     let input_tensor = image.unsqueeze(0).to_device(device);

//     // Run inference with no_grad
//     let output = no_grad(|| model.forward_ts(&[input_tensor]))?;

//     // Apply softmax to get probabilities
//     let probabilities = output.softmax(-1, Kind::Float);

//     // Get top-5 predictions
//     let (top_probs, top_indices) = probabilities.topk(5, 1, true, true);
//     let top_probs: Vec<f32> = top_probs.squeeze().try_into()?;
//     let top_indices: Vec<i64> = top_indices.squeeze().try_into()?;

//     // Load class labels
//     let labels: Vec<&str> = include_str!("imagenet_classes.txt").lines().collect();

//     println!("\n🏆 Top-5 Predictions (Pretrained Model):");
//     for (i, (&idx, &prob)) in top_indices.iter().zip(top_probs.iter()).enumerate() {
//         println!("{:>2}. {:<30} — {:.2}%", i + 1, labels[idx as usize], prob * 100.0);
//     }

//     Ok(())
// }

use axum::{ Router, extract::State, response::Json, routing::post };
use axum_extra::extract::Multipart;
use serde_json::json;
use std::{ net::SocketAddr, sync::Arc };
use tokio::sync::Mutex;
use tch::{ CModule, Device, Tensor, Kind };

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Load the model and share it using Arc<Mutex<>>
    let model = Arc::new(
        Mutex::new(CModule::load_on_device("resnet18.pt", Device::cuda_if_available())?)
    );

    // Attach the model as global state
    let app = Router::new().route("/predict", post(predict_handler)).with_state(model.clone());

    let addr = SocketAddr::from(([127, 0, 0, 1], 8080));
    println!("🚀 Server running at http://{addr}/predict");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn predict_handler(
    State(model): State<Arc<Mutex<CModule>>>,
    mut multipart: Multipart
) -> Result<Json<serde_json::Value>, (axum::http::StatusCode, Json<serde_json::Value>)> {
    while
        let Some(field) = multipart
            .next_field().await
            .map_err(|_| {
                (axum::http::StatusCode::BAD_REQUEST, Json(json!({ "error": "Invalid form data" })))
            })?
    {
        let data = field
            .bytes().await
            .map_err(|_| {
                (
                    axum::http::StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "Failed to read file bytes" })),
                )
            })?;

        // 🧠 Load and preprocess image
        let image = image
            ::load_from_memory(&data)
            .map_err(|_| {
                (
                    axum::http::StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "Invalid image format" })),
                )
            })?
            .to_rgb8();

        let resized = image::imageops::resize(
            &image,
            224,
            224,
            image::imageops::FilterType::Nearest
        );
        let img_data = resized.into_raw();

        let tensor =
            Tensor::from_slice(&img_data)
                .view([224, 224, 3])
                .permute(&[2, 0, 1])
                .unsqueeze(0)
                .to_kind(Kind::Float) / 255.0;

        let tensor = tensor.to_device(Device::cuda_if_available());

        let model = model.lock().await;
        let output = model
            .forward_ts(&[tensor])
            .map_err(|_| {
                (
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": "Failed to run inference" })),
                )
            })?;

        let probabilities = output.softmax(-1, Kind::Float);
        let (confidence, class_index) = probabilities.max_dim(1, false);

        let confidence = confidence.double_value(&[]);
        let class_index = class_index.int64_value(&[]);

        return Ok(
            Json(
                json!({
            "class_index": class_index,
            "confidence": format!("{:.2}%", confidence * 100.0)
        })
            )
        );
    }

    Err((axum::http::StatusCode::BAD_REQUEST, Json(json!({ "error": "No file uploaded" }))))
}
