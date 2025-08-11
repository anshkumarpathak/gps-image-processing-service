// server.js
const express = require('express');
const multer = require('multer');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs').promises;
const sharp = require('sharp');

const app = express();
const PORT = process.env.PORT || 3000;

// Configure multer for file uploads
const storage = multer.memoryStorage();
const upload = multer({ 
    storage: storage,
    limits: {
        fileSize: 10 * 1024 * 1024 // 10MB limit
    },
    fileFilter: (req, file, cb) => {
        const allowedTypes = /jpeg|jpg|png|gif|bmp/;
        const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
        const mimetype = allowedTypes.test(file.mimetype);
        
        if (mimetype && extname) {
            return cb(null, true);
        } else {
            cb(new Error('Only image files are allowed'));
        }
    }
});

// Middleware
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));

// Health check endpoint
app.get('/health', (req, res) => {
    res.json({ status: 'OK', timestamp: new Date().toISOString() });
});

/**
 * Process GPS display image
 * @param {Buffer} imageBuffer - Image buffer
 * @param {Object} sectionsConfig - Configuration for sections to extract
 * @returns {Promise<Object>} Processing result
 */
async function processGPSImage(imageBuffer, sectionsConfig = null) {
    return new Promise((resolve, reject) => {
        const pythonProcess = spawn('python', ['gps_processor.py'], {
            stdio: ['pipe', 'pipe', 'pipe']
        });
        
        let outputData = '';
        let errorData = '';
        
        // Handle stdout data
        pythonProcess.stdout.on('data', (data) => {
            outputData += data.toString();
        });
        
        // Handle stderr data
        pythonProcess.stderr.on('data', (data) => {
            errorData += data.toString();
        });
        
        // Handle process close
        pythonProcess.on('close', (code) => {
            if (code !== 0) {
                reject(new Error(`Python process exited with code ${code}: ${errorData}`));
            } else {
                try {
                    const result = JSON.parse(outputData);
                    resolve(result);
                } catch (error) {
                    reject(new Error(`Failed to parse Python output: ${error.message}`));
                }
            }
        });
        
        // Handle process error
        pythonProcess.on('error', (error) => {
            reject(new Error(`Failed to start Python process: ${error.message}`));
        });
        
        // Send input data to Python process
        const inputData = {
            image: imageBuffer.toString('base64'),
            sections_config: sectionsConfig
        };
        
        pythonProcess.stdin.write(JSON.stringify(inputData));
        pythonProcess.stdin.end();
    });
}

/**
 * Main API endpoint for processing GPS display images
 * POST /api/process-gps-image
 * 
 * Body (multipart/form-data):
 * - image: Image file
 * - sections_config: Optional JSON configuration for sections
 * 
 * OR Body (JSON):
 * - image: Base64 encoded image string
 * - sections_config: Optional configuration object
 */
app.post('/api/process-gps-image', upload.single('image'), async (req, res) => {
    try {
        let imageBuffer;
        let sectionsConfig = null;
        
        // Handle multipart/form-data upload
        if (req.file) {
            imageBuffer = req.file.buffer;
            
            // Parse sections config if provided
            if (req.body.sections_config) {
                try {
                    sectionsConfig = JSON.parse(req.body.sections_config);
                } catch (e) {
                    return res.status(400).json({
                        success: false,
                        error: 'Invalid sections_config JSON'
                    });
                }
            }
        }
        // Handle JSON base64 upload
        else if (req.body.image) {
            try {
                // Remove data URL prefix if present
                const base64Data = req.body.image.replace(/^data:image\/\w+;base64,/, '');
                imageBuffer = Buffer.from(base64Data, 'base64');
                sectionsConfig = req.body.sections_config;
            } catch (error) {
                return res.status(400).json({
                    success: false,
                    error: 'Invalid base64 image data'
                });
            }
        } else {
            return res.status(400).json({
                success: false,
                error: 'No image provided'
            });
        }
        
        // Optional: Preprocess image with sharp (resize if too large)
        const metadata = await sharp(imageBuffer).metadata();
        if (metadata.width > 2000 || metadata.height > 2000) {
            imageBuffer = await sharp(imageBuffer)
                .resize(2000, 2000, { 
                    fit: 'inside',
                    withoutEnlargement: true 
                })
                .toBuffer();
        }
        
        // Process the image
        const result = await processGPSImage(imageBuffer, sectionsConfig);
        
        // Send response
        res.json(result);
        
    } catch (error) {
        console.error('Error processing image:', error);
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

/**
 * Endpoint to update section configurations
 * POST /api/update-sections-config
 */
app.post('/api/update-sections-config', async (req, res) => {
    try {
        const { sections_config } = req.body;
        
        if (!sections_config) {
            return res.status(400).json({
                success: false,
                error: 'sections_config is required'
            });
        }
        
        // Validate the configuration structure
        const validConfig = validateSectionsConfig(sections_config);
        if (!validConfig.valid) {
            return res.status(400).json({
                success: false,
                error: validConfig.error
            });
        }
        
        // Save configuration to file (optional)
        await fs.writeFile(
            'sections_config.json',
            JSON.stringify(sections_config, null, 2)
        );
        
        res.json({
            success: true,
            message: 'Configuration updated successfully',
            sections_config
        });
        
    } catch (error) {
        console.error('Error updating configuration:', error);
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

/**
 * Get current sections configuration
 * GET /api/sections-config
 */
app.get('/api/sections-config', async (req, res) => {
    try {
        let config;
        try {
            const configData = await fs.readFile('sections_config.json', 'utf8');
            config = JSON.parse(configData);
        } catch (error) {
            // Return default configuration if file doesn't exist
            config = getDefaultSectionsConfig();
        }
        
        res.json({
            success: true,
            sections_config: config
        });
        
    } catch (error) {
        console.error('Error getting configuration:', error);
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

/**
 * Test endpoint with sample image
 * GET /api/test
 */
app.get('/api/test', async (req, res) => {
    try {
        // This endpoint can be used for testing with a sample image
        res.json({
            success: true,
            message: 'GPS Image Processing API is running',
            endpoints: {
                'POST /api/process-gps-image': 'Process GPS display image',
                'GET /api/sections-config': 'Get current sections configuration',
                'POST /api/update-sections-config': 'Update sections configuration',
                'GET /health': 'Health check'
            },
            example_request: {
                method: 'POST',
                url: '/api/process-gps-image',
                body: {
                    image: 'base64_encoded_image_string',
                    sections_config: {
                        distance_center: {
                            coords: [220, 280, 340, 330],
                            target_value: '3.60'
                        }
                    }
                }
            }
        });
    } catch (error) {
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

/**
 * Validate sections configuration
 */
function validateSectionsConfig(config) {
    if (typeof config !== 'object' || config === null) {
        return { valid: false, error: 'Configuration must be an object' };
    }
    
    for (const [key, value] of Object.entries(config)) {
        if (!value.coords || !Array.isArray(value.coords) || value.coords.length !== 4) {
            return { 
                valid: false, 
                error: `Invalid coords for section ${key}. Must be array of 4 numbers [x1, y1, x2, y2]` 
            };
        }
        
        // Check if all coordinates are numbers
        if (!value.coords.every(coord => typeof coord === 'number')) {
            return { 
                valid: false, 
                error: `All coordinates for section ${key} must be numbers` 
            };
        }
    }
    
    return { valid: true };
}

/**
 * Get default sections configuration
 */
function getDefaultSectionsConfig() {
    return {
        distance_center: {
            coords: [220, 280, 340, 330],
            target_value: '3.60'
        },
        altitude: {
            coords: [50, 50, 200, 100],
            target_value: ''
        },
        temperature: {
            coords: [250, 50, 400, 100],
            target_value: ''
        },
        compass: {
            coords: [50, 150, 200, 200],
            target_value: ''
        },
        coordinates: {
            coords: [250, 150, 400, 200],
            target_value: ''
        }
    };
}

// Error handling middleware
app.use((error, req, res, next) => {
    if (error instanceof multer.MulterError) {
        if (error.code === 'LIMIT_FILE_SIZE') {
            return res.status(400).json({
                success: false,
                error: 'File size too large. Maximum size is 10MB'
            });
        }
    }
    
    console.error('Unhandled error:', error);
    res.status(500).json({
        success: false,
        error: 'Internal server error'
    });
});

// Start server
app.listen(PORT, () => {
    console.log(`GPS Image Processing API running on port ${PORT}`);
    console.log(`Test the API at: http://localhost:${PORT}/api/test`);
});

module.exports = app;
