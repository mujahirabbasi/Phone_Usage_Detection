import tensorflow as tf
import numpy as np

def test_model():
    """Test if the TensorFlow Lite model loads and runs correctly"""
    
    model_path = "model.tflite"
    
    try:
        print("🔍 Loading TensorFlow Lite model...")
        
        # Load the model
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print("✅ Model loaded successfully!")
        print(f"📊 Input shape: {input_details[0]['shape']}")
        print(f"📊 Input type: {input_details[0]['dtype']}")
        print(f"📊 Number of outputs: {len(output_details)}")
        
        # Test with dummy input
        print("\n🧪 Testing inference with dummy input...")
        
        # Create dummy input based on model's expected input shape
        input_shape = input_details[0]['shape']
        dummy_input = np.random.randint(0, 255, input_shape, dtype=np.uint8)
        
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], dummy_input)
        
        # Run inference
        interpreter.invoke()
        
        # Get outputs
        for i, output in enumerate(output_details):
            output_data = interpreter.get_tensor(output['index'])
            print(f"📤 Output {i}: shape {output_data.shape}, type {output_data.dtype}")
        
        print("✅ Inference test successful!")
        print("\n🎯 Your model is ready to use!")
        
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False
    
    return True

if __name__ == "__main__":
    test_model()
